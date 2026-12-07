"""Many beam-configuration parameters: general transport, SnowStorm response estimation, comparators.

Parameters (offsets from nominal, all with Gaussian priors):
  0 horn-1 current (relative)   1 horn-2 current (relative)   2 horn-1 x   3 horn-1 y   4 horn-2 x
  5 horn-2 y                    6 target z                     7 beam x     8 beam y

Response estimators for Delta Phi(t) = Phi(theta0 + sigma * t) - Phi(theta0), t in prior-sigma units:
  pm_linear     +-1 sigma re-tracking per parameter, gradient only            (2 x 9 runs; current practice)
  pm_separable  same runs, plus each parameter's own curvature; no cross terms
  ss_linear     SnowStorm: one ensemble in which every (hadron, decay copy) gets its own random t;
                per-bin regression of the response on t
  ss_quadratic  the same ensemble, regression on t and all products t_a t_b (54 features): gradient,
                curvature AND couplings
Beam-specific improvement over IceCube's SnowStorm: every ensemble unit is also transported at the
nominal configuration with the SAME decay draw, and the regression is done on the difference
(a control variate), so hadron-sampling noise cancels.
The regression noise of each estimator is returned as a per-bin variance (prior expectation over t),
for the likelihood (lesson from the stress test: response noise is not negligible at high statistics).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import beamline as bl
from .hadprod import BR_MUNU, CTAU, M_MU, MASS, SPECIES

NAMES = ("horn-1 current", "horn-2 current", "horn-1 x", "horn-1 y", "horn-2 x", "horn-2 y",
         "target z", "beam x", "beam y")
SIGMA = np.array([0.005, 0.005, 0.001, 0.001, 0.001, 0.001, 0.005, 0.0005, 0.0005])
P = len(NAMES)
PAIRS = [(a, b) for a in range(P) for b in range(a, P)]
NF = P + len(PAIRS)


def features(t):
    t = np.atleast_2d(t)
    q = np.stack([t[:, a] * t[:, b] for a, b in PAIRS], 1)
    return np.hstack([t, q])


def dfeatures(t):
    """d phi / d t for one t: (NF, P)."""
    t = np.asarray(t, float)
    D = np.zeros((NF, P))
    D[:P, :] = np.eye(P)
    for k, (a, b) in enumerate(PAIRS):
        D[P + k, a] += t[b]
        D[P + k, b] += t[a]
    return D


def transport_ext(h, th, u, geo=bl.LBNF_LIKE):
    """One copy, general configuration offsets th: (P,) or (n, P) absolute offsets. Returns (E_nu, w) (n, ndet)."""
    th = np.broadcast_to(np.asarray(th, float), (h["n"], P))
    g = geo
    I1, I2 = 1.0 + th[:, 0], 1.0 + th[:, 1]
    p = h["p"]
    m = np.array([MASS[s] for s in SPECIES])[h["sp"]]
    ctau = np.array([CTAU[s] for s in SPECIES])[h["sp"]]
    br = np.array([BR_MUNU[s] for s in SPECIES])[h["sp"]]
    tx, ty = h["tx"], h["ty"]
    z = h["z0"] + th[:, 6]
    x0 = h["x0"] + th[:, 7]
    y0 = h["y0"] + th[:, 8]
    x = x0 + tx * (g.z_h1 - z)
    y = y0 + ty * (g.z_h1 - z)
    xr, yr = x - th[:, 2], y - th[:, 3]
    alive = np.hypot(xr, yr) < g.rout1
    tx = np.where(alive, tx - g.k1 * I1 * xr / p, tx)
    ty = np.where(alive, ty - g.k1 * I1 * yr / p, ty)
    x = x + tx * (g.z_h2 - g.z_h1)
    y = y + ty * (g.z_h2 - g.z_h1)
    alive &= np.hypot(x, y) < g.r_shield
    x2, y2 = x - th[:, 4], y - th[:, 5]
    kick = (np.hypot(x2, y2) < g.rout2) & alive
    tx = np.where(kick, tx - g.k2 * I2 * x2 / p, tx)
    ty = np.where(kick, ty - g.k2 * I2 * y2 / p, ty)
    gbct = p / m * ctau
    a = np.exp(-(g.z_dp0 - g.z_h2) / gbct)
    b = np.exp(-(g.z_dp1 - g.z_h2) / gbct)
    pdec = a - b
    s = -gbct * np.log(np.clip(a - u * pdec, 1e-300, None))
    zd = g.z_h2 + s
    xd = x + tx * s
    yd = y + ty * s
    ok = alive & (np.hypot(xd, yd) < g.r_dp) & (pdec > 0)
    det_x = np.asarray(g.det_x)
    E = np.hypot(p, m)
    nrm = np.sqrt(1 + tx ** 2 + ty ** 2)
    ux, uy, uz = tx / nrm, ty / nrm, 1 / nrm
    estar = (m ** 2 - M_MU ** 2) / (2 * m)
    dx = det_x[None, :] - xd[:, None]
    dy = -yd[:, None]
    dzz = (g.z_det - zd)[:, None]
    dist = np.sqrt(dx ** 2 + dy ** 2 + dzz ** 2)
    cos = (dx * ux[:, None] + dy * uy[:, None] + dzz * uz[:, None]) / dist
    enu = (m ** 2 - M_MU ** 2)[:, None] / (2 * (E[:, None] - p[:, None] * cos))
    w = (br * pdec)[:, None] * (enu / estar[:, None]) ** 2 / (4 * np.pi * dist ** 2)
    return enu, np.where(ok[:, None], w, 0.0)


def _contrib(h, th, u, geo, sl):
    """Sparse (hadrons in slice x bins) contributions for one copy."""
    hs = {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in h.items()}
    hs["n"] = sl.stop - sl.start
    th_s = th if np.ndim(th) == 1 else th[sl]
    enu, w = transport_ext(hs, th_s, u[sl], geo)
    fb = bl._flat_bins(enu, w)
    ok = fb >= 0
    rows = np.broadcast_to(np.arange(hs["n"])[:, None], fb.shape)[ok]
    return sp.csr_matrix((w[ok], (rows, fb[ok])), shape=(hs["n"], geo.ndet * bl.NE))


def nominal_G(h, udec, geo):
    """G (bins x hadrons) at the nominal configuration, averaged over decay copies."""
    C = udec.shape[0]
    blocks = []
    for sl, _ in bl._chunks(h):
        acc = None
        for c in range(C):
            m = _contrib(h, np.zeros(P), udec[c], geo, sl)
            acc = m if acc is None else acc + m
        blocks.append(acc / C)
    return sp.vstack(blocks).T.tocsr()


def shift(h, t, udec, geo, weight, agg=None):
    """Delta Phi at t (prior-sigma units) vs nominal, same hadrons and decay draws, with stat error.
    agg: optional (n_obs, nb) aggregation (e.g. per-position totals); errors are then exact for the aggregates
    (a neutrino migrating between bins inside one aggregate adds no noise)."""
    th = np.asarray(t, float) * SIGMA
    C = udec.shape[0]
    nb = geo.ndet * bl.NE if agg is None else agg.shape[0]
    d = np.zeros(nb); v = np.zeros(nb)
    for sl, _ in bl._chunks(h):
        D = None
        for c in range(C):
            m = (_contrib(h, th, udec[c], geo, sl) - _contrib(h, np.zeros(P), udec[c], geo, sl)) / C
            D = m if D is None else D + m
        D = D.multiply(weight[sl][:, None]).tocsr()
        if agg is not None:
            Da = np.asarray(D @ agg.T)
            d += Da.sum(0); v += (Da ** 2).sum(0)
            continue
        d += np.asarray(D.sum(0)).ravel()
        v += np.asarray(D.power(2).sum(0)).ravel()
    return d, np.sqrt(v)


def _moment_matrices(S, n_mc=400_000, seed=3):
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n_mc, P))
    phiS, phi1 = features(S * t), features(t)
    return phiS.T @ phiS / n_mc, phi1.T @ phi1 / n_mc


def snowstorm(h, geo, weight, K=8, S=1.5, seed=11, t_eval=None, agg=None):
    """Quadratic SnowStorm over decay copies with a nominal control variate.

    Returns dict(beta (NF x nb), var_quad (nb), var_lin (nb)): Delta Phi(t) = features(t) @ beta;
    variances are the prior expectation (t ~ N(0, 1)) of the regression noise of the predicted shift.
    t_eval: optional (m, P) points at which the EXACT regression-noise variance of the prediction is also
    returned (var_quad_at, var_lin_at: (m, nb)), for validation.
    """
    rng = np.random.default_rng(seed)
    n = h["n"]
    u = rng.random((K, n))
    A, Q = _moment_matrices(S)
    Ai = np.linalg.inv(A)
    Mq = Ai @ Q @ Ai
    Ml = np.zeros_like(Mq); Ml[:P, :P] = np.linalg.inv(A[:P, :P]) @ Q[:P, :P] @ np.linalg.inv(A[:P, :P])
    nb = geo.ndet * bl.NE
    XtY = np.zeros((NF, nb)); vq = np.zeros(nb); vl = np.zeros(nb)
    if t_eval is not None:
        fe = features(np.atleast_2d(t_eval))                     # (m, NF)
        Gq = fe @ Ai                                             # prediction weights per unit feature
        Gl = fe[:, :P] @ np.linalg.inv(A[:P, :P])
        nv = nb if agg is None else agg.shape[0]
        vq_at = np.zeros((fe.shape[0], nv)); vl_at = np.zeros((fe.shape[0], nv))
        vq_fine = np.zeros((fe.shape[0], nb))
    for c in range(K):
        t = S * rng.standard_normal((n, P))
        for sl, _ in bl._chunks(h):
            D = (_contrib(h, t[sl] * SIGMA, u[c], geo, sl) - _contrib(h, np.zeros(P), u[c], geo, sl))
            D = D.multiply(weight[sl][:, None]).tocsr()
            phi = features(t[sl])
            XtY += (D.T @ phi).T
            D2 = D.power(2).T
            vq += D2 @ np.einsum("ij,jk,ik->i", phi, Mq, phi)
            vl += D2 @ np.einsum("ij,jk,ik->i", phi, Ml, phi)
            if t_eval is not None:
                D2e = D2 if agg is None else sp.csr_matrix(np.asarray(D @ agg.T) ** 2).T
                vq_at += (D2e @ ((phi @ Gq.T) ** 2)).T
                vl_at += (D2e @ ((phi[:, :P] @ Gl.T) ** 2)).T
                vq_fine += (D2 @ ((phi @ Gq.T) ** 2)).T
    beta = Ai @ XtY / K
    out = dict(beta=beta, var_quad=vq / K ** 2, var_lin=vl / K ** 2, K=K, S=S)
    if t_eval is not None:
        out["var_quad_at"], out["var_lin_at"] = vq_at / K ** 2, vl_at / K ** 2
        out["var_quad_at_fine"] = vq_fine / K ** 2
    return out


def pm_sigma(h, udec, geo, weight, agg=None):
    """+-1 sigma re-tracking per parameter: returns dict(beta_lin, beta_sep (NF x nb), var_lin, var_sep,
    e_plus, e_minus (P x nb) for exact noise at any t)."""
    nb = geo.ndet * bl.NE
    bl_ = np.zeros((NF, nb)); bs = np.zeros((NF, nb)); vl = np.zeros(nb)
    EP = np.zeros((P, nb)); EM = np.zeros((P, nb))
    na = None if agg is None else agg.shape[0]
    EPa = None if agg is None else np.zeros((P, na)); EMa = None if agg is None else np.zeros((P, na))
    for j in range(P):
        e = np.zeros(P); e[j] = 1.0
        dp, ep = shift(h, e, udec, geo, weight)
        dm, em = shift(h, -e, udec, geo, weight)
        bl_[j] = bs[j] = 0.5 * (dp - dm)
        bs[P + PAIRS.index((j, j))] = 0.5 * (dp + dm)
        vl += 0.25 * (ep ** 2 + em ** 2)
        EP[j], EM[j] = ep, em
        if agg is not None:
            EPa[j] = shift(h, e, udec, geo, weight, agg)[1]
            EMa[j] = shift(h, -e, udec, geo, weight, agg)[1]
    return dict(beta_lin=bl_, beta_sep=bs, var_lin=vl, var_sep=4 * vl, e_plus=EP, e_minus=EM,
                e_plus_agg=EPa, e_minus_agg=EMa)


def pm_var_at(pm, t, separable, agg=False):
    """Exact noise variance of the +-1 sigma prediction at t (per bin, or per aggregate if agg)."""
    t = np.asarray(t, float)[:, None]
    ep, em = (pm["e_plus_agg"], pm["e_minus_agg"]) if agg else (pm["e_plus"], pm["e_minus"])
    if separable:
        return (ep ** 2 * ((t + t ** 2) / 2) ** 2 + em ** 2 * ((t ** 2 - t) / 2) ** 2).sum(0)
    return (t ** 2 / 4 * (ep ** 2 + em ** 2)).sum(0)


class ResponseFlux:
    """Beam flux with a P-parameter configuration response:
       Phi(delta, t) = Phi_evt(delta) * (1 + DeltaPhi_0(t) / Phi_0)      (relative response, hadron-model independent
                                                                          to first order in delta x t)."""
    n_local = P

    def __init__(self, name, geo, h, anc, G0, beta, rvar):
        self.name, self.geo, self.h, self.anc = name, geo, h, anc
        self.ndet = geo.ndet
        self.w0 = h["w0"].copy()
        self.G = G0
        self.beta = beta
        self._rv = rvar
        phi00 = G0 @ self.w0
        with np.errstate(invalid="ignore", divide="ignore"):
            self.rel = np.where(phi00 > 0, beta / phi00[None, :], 0.0)          # (NF, nb)

    @property
    def nb(self):
        return self.ndet * bl.NE

    def weights(self, d):
        return self.w0 * np.exp(self.anc.lnW(d))

    def _r(self, t):
        return features(t)[0] @ self.rel

    def value(self, d, t):
        return (self.G @ self.weights(d)) * (1.0 + self._r(t))

    def jac_d(self, d, t):
        w = self.weights(d)
        J = (self.G @ self.anc.dlnW(d).multiply(w[:, None]).tocsr()).toarray()
        return J * (1.0 + self._r(t))[:, None]

    def jac_t(self, d, t):
        f = self.G @ self.weights(d)
        return f[:, None] * (self.rel.T @ dfeatures(t))

    def response_var(self, t=None, mask=None):
        return self._rv if mask is None else self._rv[mask]


def smooth(beta, var, ndet, n_nodes=20, var_at_fine=None):
    """Smooth every response coefficient in ln E, per detector position, by noise-weighted least squares on
    a piecewise-linear basis.  Beam-configuration responses are smooth functions of energy; their MC noise
    is not.  Returns (beta_s, var_s[, var_at_s]) with the noise propagated through the projection (diagonal)."""
    lnE = np.log(np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1]))
    nodes = np.linspace(lnE[0], lnE[-1], n_nodes)
    j = np.clip(np.searchsorted(nodes, lnE) - 1, 0, n_nodes - 2)
    tt = (lnE - nodes[j]) / (nodes[j + 1] - nodes[j])
    B = np.zeros((bl.NE, n_nodes)); B[np.arange(bl.NE), j] = 1 - tt; B[np.arange(bl.NE), j + 1] += tt
    beta_s = np.zeros_like(beta); var_s = np.zeros_like(var)
    va = None if var_at_fine is None else np.zeros_like(var_at_fine)
    for d in range(ndet):
        sl = slice(d * bl.NE, (d + 1) * bl.NE)
        v = var[sl]
        w = np.where(v > 0, 1.0 / np.maximum(v, 1e-300), 0.0)
        if not np.any(w > 0):
            continue
        w = np.where(v > 0, w, w[w > 0].min() * 1e-6)
        BtW = B.T * w[None, :]
        Hm = B @ np.linalg.solve(BtW @ B + 1e-12 * np.eye(n_nodes), BtW)          # hat matrix
        beta_s[:, sl] = beta[:, sl] @ Hm.T
        var_s[sl] = (Hm ** 2) @ v
        if va is not None:
            va[:, sl] = var_at_fine[:, sl] @ (Hm ** 2).T
    return (beta_s, var_s) if va is None else (beta_s, var_s, va)
