"""Joint flux error model for several runs and several facilities.

Model for run r of facility f, at beam configuration theta and hadron-production point nu:

    Phi_r(theta, nu) = sum_i c_i(theta) * fold(T_{f,i}, n_f(nu))         (bin-by-bin interpolation)

Every uncertainty is carried as a RESPONSE, never as an interpolated covariance:

  hadron production  J_r^nu = sum_i c_i(theta_r) T_{f,i} . dn_f/dnu   columns labelled by SHARED nu IDs
  beam configuration b_r = dPhi/dtheta, H_r = d2Phi/dtheta2 at theta_r  (exact: Phi is a polynomial in theta)
                     theta_r = theta_r0 + delta_common(f) + delta_run(r)
  interpolation      per-bin variance from hold-out residuals beyond their own statistical noise
  MC statistics      Poisson bootstrap of the stored target-stage hadrons, run through the whole chain

Covariances are assembled only at the end:

  C = J^nu J^nu^T                                                  (shared across facilities)
    + [b_a S_ab b_b^T + 1/2 tr(H_a S_ab H_b S_ba)]                 (shared across runs of a facility)
    + C_stat (bootstrap; shared across runs that reuse the same hadrons)
    + diag(var_interp)
  mean shift_r = 1/2 tr(H_r S_rr)          (what +-1 sigma treatments drop)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import beamline as bl
from . import hadprod as hp
from . import kernel as kn
from . import morph as mm

PARAMS = ("I", "hx", "dz")


# ------------------------------------------------------------ shared nu basis
def nu_basis(model: hp.HPModel):
    """The shared nuisance basis of the hadron-production database.

    Returns (ids, points): ids are stable strings, points[k] = (plus, minus)
    nuisance points at +-1 sigma.  NA61 block: eigenvectors of the full
    covariance (Hessian set).  Uncovered block: one entry per explicit
    parameter.  Every facility that uses the same database gets the same ids,
    which is what makes cross-facility correlations come out by construction.
    """
    ids, pts = [], []
    for k in range(hp.NB):
        ids.append(f"na61_eig_{k:03d}")
        pts.append((model.eigen_shift(k, +1.0), model.eigen_shift(k, -1.0)))
    for k, (name, _) in enumerate(hp.UNCOV):
        ids.append("uncov:" + name)
        pts.append((model.uncov_shift(k, +1.0), model.uncov_shift(k, -1.0)))
    return ids, pts


def database_version(model: hp.HPModel):
    h = hashlib.sha1(model.d0.tobytes() + model.C.tobytes()).hexdigest()[:12]
    return f"toy-NA61-{h}"


# ------------------------------------------------------------- priors / runs
@dataclass
class ThetaPrior:
    """Gaussian prior on beam-configuration offsets, split by what is physically shared.

    sigma_common: offsets common to every run of the facility (alignment that
                  persists, current-monitor calibration, target geometry)
    sigma_run:    offsets independent between runs (re-alignment, period-to-period drift)
    """
    sigma_common: np.ndarray
    sigma_run: np.ndarray

    def block(self, same_run: bool):
        S = np.diag(np.asarray(self.sigma_common, float) ** 2)
        if same_run:
            S = S + np.diag(np.asarray(self.sigma_run, float) ** 2)
        return S

    def sample(self, rng, n_runs):
        common = rng.standard_normal(3) * self.sigma_common
        return [common + rng.standard_normal(3) * self.sigma_run for _ in range(n_runs)]


@dataclass
class Run:
    name: str
    theta0: np.ndarray


def theta_moments(B, H, S):
    """Cross-covariance and mean shift from a quadratic response under Gaussian offsets.

    B: list of (nb_a, P) gradients, H: list of (nb_a, P, P) Hessians, one per run;
    S[a][b]: (P, P) prior covariance between the offsets of runs a and b.
    Returns (mean_shift list, covariance blocks dict[(a, b)]).
    Exact for a quadratic response (Isserlis): linear and quadratic terms do not correlate.
    """
    n = len(B)
    mean = [0.5 * np.einsum("kpq,qp->k", H[a], S[a][a]) for a in range(n)]
    cov = {}
    for a in range(n):
        for b in range(n):
            Sab, Sba = S[a][b], S[b][a]
            if not np.any(Sab):
                cov[a, b] = np.zeros((B[a].shape[0], B[b].shape[0]))
                continue
            cov[a, b] = B[a] @ Sab @ B[b].T + 0.5 * np.einsum("kpq,qr,lrs,sp->kl", H[a], Sab, H[b], Sba)
    return mean, cov


# -------------------------------------------------------------- the facility
class Facility:
    """Everything one facility publishes: kernels on its theta grid, its runs and priors,
    and the response to the shared nu basis."""

    def __init__(self, name, geo, h, udec, grid_axes, prior: ThetaPrior, runs, model: hp.HPModel,
                 binning=kn.COARSE, log=print):
        self.name, self.geo, self.h, self.udec = name, geo, h, udec
        self.prior, self.runs, self.model = prior, list(runs), model
        self.grid = mm.Grid(grid_axes)
        self.row, self.NR = kn.row_index(h, binning)
        self.W0 = model.weights(h, model.nominal())
        self.n_nom = kn.hadron_yield(h, self.row, self.NR, self.W0)
        self.nb = geo.ndet * bl.NE
        self.log = log

        # kernels at every grid node; transport caches kept only where a run sits
        need = set()
        for r in self.runs:
            need |= set(np.flatnonzero(np.abs(self.coeffs(r.theta0, r)) > 1e-12))
        self.cache, T = {}, []
        for i, p in enumerate(self.grid.points):
            cache = bl.transport_cache(h, bl.Config(*p), udec, geo)
            T.append(kn.kernel_from_cache(cache, h, self.row, self.NR))
            if i in need:
                self.cache[i] = cache
        self.T = np.stack(T)                                       # (G, rows, det, E)
        self.F_nodes = np.stack([kn.fold(t, self.n_nom) for t in self.T]).reshape(len(T), -1)

        # response of the hadron yields to the shared nu basis (symmetric +-1 sigma)
        self.nu_ids, pts = nu_basis(model)
        dn = []
        for plus, minus in pts:
            n_p = kn.hadron_yield(h, self.row, self.NR, model.weights(h, plus))
            n_m = kn.hadron_yield(h, self.row, self.NR, model.weights(h, minus))
            dn.append(0.5 * (n_p - n_m))
        self.dn = np.stack(dn, 1)                                  # (rows, n_nu)

    # -- interpolation
    def coeffs(self, theta, run):
        return self.grid.coeffs(theta, anchor=run.theta0)

    def flux(self, theta, run, n=None):
        c = self.coeffs(theta, run)
        if n is None:
            return c @ self.F_nodes
        nz = np.flatnonzero(np.abs(c) > 1e-12)
        return sum(c[i] * kn.fold(self.T[i], n).ravel() for i in nz)

    def kernel_at(self, theta, run):
        c = self.coeffs(theta, run)
        nz = np.flatnonzero(np.abs(c) > 1e-12)
        return np.tensordot(c[nz], self.T[nz], axes=(0, 0))

    # -- responses
    def jacobian_nu(self, run, theta=None):
        """(nb, n_nu): exact interpolation of the grid-node Jacobians (linear in templates)."""
        Tint = self.kernel_at(run.theta0 if theta is None else theta, run)
        return np.tensordot(Tint, self.dn, axes=(0, 0)).reshape(self.nb, -1)

    def theta_derivs(self, run):
        """b = dPhi/dtheta (nb, 3) and H (nb, 3, 3) at the run's nominal configuration.

        Phi(theta) is a tensor-product quadratic inside the run's anchored segment,
        so central differences with any step inside the segment are exact.
        """
        t0 = np.asarray(run.theta0, float)
        step = np.array([np.diff(a).min() / 2 for a in self.grid.axes])
        f = lambda t: self.flux(t, run)
        f0 = f(t0)
        P = len(t0)
        B = np.zeros((self.nb, P)); H = np.zeros((self.nb, P, P))
        for p in range(P):
            e = np.zeros(P); e[p] = step[p]
            fp, fm = f(t0 + e), f(t0 - e)
            B[:, p] = (fp - fm) / (2 * step[p])
            H[:, p, p] = (fp - 2 * f0 + fm) / step[p] ** 2
            for q in range(p + 1, P):
                g = np.zeros(P); g[q] = step[q]
                hpq = (f(t0 + e + g) - f(t0 + e - g) - f(t0 - e + g) + f(t0 - e - g)) / (4 * step[p] * step[q])
                H[:, p, q] = H[:, q, p] = hpq
        return B, H

    def prior_blocks(self):
        n = len(self.runs)
        return [[self.prior.block(a == b) for b in range(n)] for a in range(n)]

    # -- interpolation error from hold-outs
    def interp_variance(self, run, n_holdout, rng):
        """Per-bin variance of (interpolated shift - direct re-tracked shift) at configurations
        drawn from the run's prior, minus the hold-out's own statistical variance."""
        cfg0 = bl.Config(*run.theta0)
        weight = self.h["w0"] * self.W0
        r2, e2 = np.zeros(self.nb), np.zeros(self.nb)
        S = self.prior.block(True)
        for _ in range(n_holdout):
            t = run.theta0 + rng.multivariate_normal(np.zeros(3), S)
            d, e = bl.direct_shift(self.h, bl.Config(*t), cfg0, self.udec, weight, self.geo)
            pred = self.flux(t, run) - self.flux(run.theta0, run)
            r2 += (pred - d.ravel()) ** 2 / n_holdout
            e2 += e.ravel() ** 2 / n_holdout
        return np.clip(r2 - e2, 0.0, None), r2, e2

    # -- MC statistics
    def bootstrap(self, n_rep, rng):
        """(n_rep, n_runs * nb) replicas of the nominal run fluxes, every run from the SAME
        resampled hadrons, so cross-run statistical correlations are kept."""
        out = np.zeros((n_rep, len(self.runs) * self.nb))
        for b in range(n_rep):
            p = rng.poisson(1.0, self.h["n"]).astype(float)
            n_b = kn.hadron_yield(self.h, self.row, self.NR, self.W0 * p)
            for k, r in enumerate(self.runs):
                c = self.coeffs(r.theta0, r)
                acc = np.zeros(self.nb)
                for i in np.flatnonzero(np.abs(c) > 1e-12):
                    T = kn.kernel_from_cache(self.cache[i], self.h, self.row, self.NR, p)
                    acc += c[i] * kn.fold(T, n_b).ravel()
                out[b, k * self.nb:(k + 1) * self.nb] = acc
        return out

    # -- publish
    def release(self, n_boot=200, n_holdout=8, seed=0):
        """Everything a joint analysis needs, as plain arrays (see release.py for I/O)."""
        rng = np.random.default_rng(seed)
        R = len(self.runs)
        nominal = np.stack([self.flux(r.theta0, r) for r in self.runs])
        J = np.stack([self.jacobian_nu(r) for r in self.runs])
        BH = [self.theta_derivs(r) for r in self.runs]
        self.log(f"  [{self.name}] responses done; bootstrap ({n_boot}) ...")
        reps = self.bootstrap(n_boot, rng)
        C_stat = np.cov(reps, rowvar=False)
        self.log(f"  [{self.name}] interpolation hold-outs ({n_holdout} per run) ...")
        vint = np.stack([self.interp_variance(r, n_holdout, rng)[0] for r in self.runs])
        return dict(
            facility=self.name, geometry=self.geo.name, det_x=np.asarray(self.geo.det_x), E_edges=bl.E_EDGES,
            run_names=[r.name for r in self.runs], theta0=np.stack([r.theta0 for r in self.runs]),
            param_names=list(PARAMS), sigma_common=np.asarray(self.prior.sigma_common, float),
            sigma_run=np.asarray(self.prior.sigma_run, float),
            nominal=nominal, nu_ids=list(self.nu_ids), J_nu=J,
            b=np.stack([x[0] for x in BH]), H=np.stack([x[1] for x in BH]),
            C_stat=C_stat, var_interp=vint, database=database_version(self.model),
            mc=dict(exit_hadrons=int(self.h["n"]), decay_copies=int(self.udec.shape[0]), n_boot=n_boot,
                    grid=[list(map(float, a)) for a in self.grid.axes]),
        )
