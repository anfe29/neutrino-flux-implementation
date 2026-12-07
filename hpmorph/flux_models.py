"""Fluxes as exact functions of the shared field (delta) and their local parameters.

Every flux is   Phi(delta, t) = G @ (w0 * exp(lnW(delta)) * local(t))
  G      sparse (bins x records): where each record's neutrinos land, from the transport
  lnW    ancestry, linear in the production field (field.Ancestry)
  local  the flux's own physics (beam configuration via kernels; primary spectrum for atmospherics)
Evaluation is exact at any parameter point (re-weighting, no linearisation), so a fit can
re-evaluate at every iteration; the Jacobian at the current point is the footprint.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import beamline as bl
from . import field as fd
from . import kernel as kn
from . import morph as mm
from .atmos import E_REF


def beam_ancestry(h):
    """Ancestry of every target-exit hadron (carbon target, 120 GeV protons)."""
    b = fd.AncestryBuilder(h["n"])
    ia = fd.a_index(12.0)
    allr = np.arange(h["n"])
    b.production(allr, h["sp"], h["pxf"], h["ppt"], np.full(h["n"], 120.0), ia)
    ter = np.flatnonzero(h["treg"] >= 0)
    sur = np.flatnonzero(h["treg"] < 0)
    if ter.size:
        b.production(ter, 2, h["txf"][ter], h["tpt"][ter], h["tpinc"][ter], ia)
        b.interaction(ter, 1, h["tpinc"][ter], ia, 1.0)
        b.path(ter, 1, h["tpinc"][ter], ia, h["ell"][ter] / h["lam"][ter])
    proj = np.where(h["sp"][sur] == 0, 1, 2)
    for pj in (1, 2):
        s = sur[proj == pj]
        b.path(s, pj, h["p"][s], ia, h["ell"][s] / h["lam"][s])
    return b.build()


def cache_to_G(cache, n_rec, nb):
    return sp.csr_matrix((cache["w"], (cache["bin"], cache["had"])), shape=(nb, n_rec))


class Flux:
    """Common interface. Subclasses define value(d, t), jac_d(d, t), jac_t(d, t)."""
    name = "flux"
    n_local = 0
    ndet = 1

    @property
    def nb(self):
        return self.ndet * bl.NE

    def weights(self, d):
        return self.w0 * np.exp(self.anc.lnW(d))

    def bootstrap_cov(self, n_rep, rng, d=None):
        d = np.zeros(fd.N_FIELD) if d is None else d
        w = self.weights(d) * self._local_w(np.zeros(self.n_local))
        reps = np.array([self.G @ (w * self._boot_mult(rng)) for _ in range(n_rep)])
        return np.cov(reps, rowvar=False)

    def _local_w(self, t):
        return 1.0

    def _boot_mult(self, rng):
        return rng.poisson(1.0, self.w0.size)

    def _unit_matrix(self):
        """Sparse (records x independent units) map; identity for beams (one exit hadron = one unit)."""
        return None

    def mc_cov(self, d=None, t=None, mask=None):
        """EXACT MC-statistical covariance of this flux (the Poisson-bootstrap expectation):
        C = A A^T with A = G diag(w) aggregated over independent simulation units.
        Full rank wherever there are entries, no sampling noise, cross-bin correlations kept."""
        d = np.zeros(fd.N_FIELD) if d is None else d
        t = np.zeros(self.n_local) if t is None else t
        w = self.weights(d) * self._local_w(t)
        A = self.G.multiply(w[None, :]).tocsr()
        U = self._unit_matrix()
        if U is not None:
            A = (A @ U).tocsr()
        if mask is not None:
            A = A[np.flatnonzero(mask)]
        return (A @ A.T).toarray()

    def response_var(self, t, mask=None):
        """MC variance of the local-parameter response at t (zero for exact local responses)."""
        n = int(mask.sum()) if mask is not None else self.nb
        return np.zeros(n)


def sample_mc_cov(G, w, mask=None, units=None):
    """Exact MC covariance for a sample given as (G, per-record weight); units: records -> unit index."""
    A = G.multiply(w[None, :]).tocsr()
    if units is not None:
        U = sp.csr_matrix((np.ones(units.size), (np.arange(units.size), units)), shape=(units.size, int(units.max()) + 1))
        A = (A @ U).tocsr()
    if mask is not None:
        A = A[np.flatnonzero(mask)]
    return (A @ A.T).toarray()


class BeamFlux(Flux):
    """A beam flux at one detector geometry.  Beam configuration theta = theta0 + scale * t
    (t standard normal); its response comes from kernels on the configuration grid, applied
    as a correction to the exact event-level flux at theta0:
        Phi = G_0 @ w(delta) + sum_i (c_i(theta) - c_i(theta0)) T_i^T n(delta)
    """
    n_local = 3

    def __init__(self, name, geo, h, udec, anc, theta0, theta_scale, grid_axes, binning=kn.COARSE):
        self.name, self.geo, self.h, self.anc = name, geo, h, anc
        self.ndet = geo.ndet
        self.w0 = h["w0"].copy()
        self.theta0 = np.asarray(theta0, float); self.scale = np.asarray(theta_scale, float)
        self.grid = mm.Grid(grid_axes)
        self.row, self.NR = kn.row_index(h, binning)
        self.R = sp.csr_matrix((np.ones(h["n"]), (self.row, np.arange(h["n"]))), shape=(self.NR, h["n"]))
        T = []
        for p in self.grid.points:
            cache = bl.transport_cache(h, bl.Config(*p), udec, geo)
            T.append(kn.kernel_from_cache(cache, h, self.row, self.NR).reshape(self.NR, -1))
        self.T = np.stack(T)                                           # (nodes, rows, nb)
        self.G = cache_to_G(bl.transport_cache(h, bl.Config(*self.theta0), udec, geo), h["n"], self.nb)
        self.c0 = self.coeffs(self.theta0)
        # MC noise of each node's shift from the nominal configuration (same hadrons, same decay draws):
        # the configuration response is built from these shifts, so their noise enters the likelihood
        cfg0 = bl.Config(*self.theta0)
        self.node_err2 = np.stack([
            np.zeros(self.nb) if np.allclose(p, self.theta0) else
            bl.direct_shift(h, bl.Config(*p), cfg0, udec, h["w0"], geo)[1].ravel() ** 2
            for p in self.grid.points])

    def coeffs(self, theta):
        return self.grid.coeffs(theta, anchor=self.theta0)

    def theta(self, t):
        return self.theta0 + self.scale * np.asarray(t, float)

    def _dT(self, t):
        dc = self.coeffs(self.theta(t)) - self.c0
        nz = np.flatnonzero(np.abs(dc) > 1e-14)
        if nz.size == 0:
            return None
        return np.tensordot(dc[nz], self.T[nz], axes=(0, 0))          # (rows, nb)

    def value(self, d, t):
        w = self.weights(d)
        out = self.G @ w
        dT = self._dT(t)
        if dT is not None:
            out = out + dT.T @ (self.R @ w)
        return out

    def jac_d(self, d, t):
        w = self.weights(d)
        D = self.anc.dlnW(d).multiply(w[:, None]).tocsr()            # (records x field)
        J = (self.G @ D).toarray()
        dT = self._dT(t)
        if dT is not None:
            J += dT.T @ (self.R @ D).toarray()
        return J

    def response_var(self, t=None, mask=None, n_draw=200, seed=0):
        """MC variance of the configuration response, as its EXPECTATION over the prior on t.

        Deliberately not evaluated at the fitted t: a covariance that depends on the fit
        parameters without the matching log-determinant term rewards the fit for moving to
        where its errors are larger (seen in the stress test as a -2 sigma horn-current drift
        and a 7% low normalisation)."""
        if not hasattr(self, "_rv"):
            rng = np.random.default_rng(seed)
            acc = np.zeros(self.nb)
            for _ in range(n_draw):
                dc = self.coeffs(self.theta(rng.standard_normal(3))) - self.c0
                acc += (dc ** 2) @ self.node_err2
            self._rv = acc / n_draw
        return self._rv if mask is None else self._rv[mask]

    def jac_t(self, d, t, step=0.5):
        w = self.weights(d)
        n = self.R @ w
        J = np.zeros((self.nb, 3))
        for k in range(3):
            e = np.zeros(3); e[k] = step
            cp, cm = self.coeffs(self.theta(t + e)), self.coeffs(self.theta(t - e))
            dc = (cp - cm) / (2 * step)
            nz = np.flatnonzero(np.abs(dc) > 1e-14)
            J[:, k] = np.tensordot(dc[nz], self.T[nz], axes=(0, 0)).T @ n
        return J


class AtmosFlux(Flux):
    """Atmospheric flux; local parameters t = (normalisation, spectral index) of the primaries."""
    n_local = 2

    def __init__(self, name, sample, sig_norm=0.10, sig_gamma=0.05):
        self.name, self.anc = name, sample["anc"]
        self.G, self.w0, self.eprim, self.prim = sample["G"], sample["w0"], sample["eprim"], sample["prim"]
        self.ndet = sample["ndet"]
        self.n_prim = int(self.prim.max()) + 1
        self.sig = np.array([sig_norm, sig_gamma])
        self.lnE = np.log(self.eprim / E_REF)

    def _local_w(self, t):
        return np.exp(self.sig[0] * t[0] - self.sig[1] * t[1] * self.lnE)

    def value(self, d, t):
        return self.G @ (self.weights(d) * self._local_w(t))

    def jac_d(self, d, t):
        w = self.weights(d) * self._local_w(t)
        return (self.G @ self.anc.dlnW(d).multiply(w[:, None]).tocsr()).toarray()

    def jac_t(self, d, t):
        w = self.weights(d) * self._local_w(t)
        return np.stack([self.sig[0] * (self.G @ w), self.G @ (w * (-self.sig[1] * self.lnE))], 1)

    def _boot_mult(self, rng):
        return rng.poisson(1.0, self.n_prim).astype(float)[self.prim]   # primaries are the independent unit

    def _unit_matrix(self):
        return sp.csr_matrix((np.ones(self.prim.size), (np.arange(self.prim.size), self.prim)),
                             shape=(self.prim.size, self.n_prim))


class Rebinned(Flux):
    """A coarse-binned view of another flux, e.g. a nu-e scattering 'standard candle' that measures the
    on-axis flux in a few energy bins with a known cross section."""

    def __init__(self, name, inner, R):
        self.name, self.inner, self.R = name, inner, np.asarray(R, float)
        self.n_local = inner.n_local
        self.ndet = 1

    @property
    def nb(self):
        return self.R.shape[0]

    def value(self, d, t):
        return self.R @ self.inner.value(d, t)

    def jac_d(self, d, t):
        return self.R @ self.inner.jac_d(d, t)

    def jac_t(self, d, t):
        return self.R @ self.inner.jac_t(d, t)

    def response_var(self, t=None, mask=None):
        v = (self.R ** 2) @ self.inner.response_var(None, None)
        return v if mask is None else v[mask]
