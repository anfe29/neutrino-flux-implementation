"""Global fit of the shared field and every flux's local parameters to all data at once.

Parameters  p = (u, t_1, t_2, ...),  all with standard-normal priors
            delta = L u    (L = Cholesky factor of the field prior: correlations live in L)
            t_k            local parameters of flux group k (beam configuration, primary spectrum)
Likelihood  y ~ N(f(p), C),  C = C_data + C_mc + C_disc   (block-diagonal over datasets)
Solver      Gauss-Newton in data space, with EXACT re-evaluation of f and its Jacobian at every
            iterate (re-weighting, never a stored linearisation); step halving if the objective rises.
Treatments  "linear"  one linear update from the prior mean, no MC-stat or discrepancy terms:
                      what a fixed-covariance analysis does
            "exact"   converged Gauss-Newton, MC statistics in the likelihood
            "robust"  "exact" + discrepancy terms (independent, smooth in ln E, per detector position)
Diagnostics per-dataset chi2 at the optimum; leave-one-out posterior-predictive chi2.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dfield

import numpy as np

from . import beamline as bl
from . import field as fd

TREATMENTS = {
    "linear": dict(linear=True, mc=False, disc=False),
    "exact": dict(linear=False, mc=True, disc=False),
    "robust": dict(linear=False, mc=True, disc=True),
}


@dataclass
class Dataset:
    name: str
    kind: str                         # "thin" or "flux"
    obj: object                       # field.ThinTarget or flux_models.Flux
    y: np.ndarray                     # measurement on the masked bins
    C_data: np.ndarray
    mask: np.ndarray = None           # flux bins used
    group: str = None                 # local-parameter group (flux datasets)
    C_mc: np.ndarray = None           # MC-statistical covariance (model + 'nature' samples), masked
    disc: float = 0.01                # discrepancy amplitude (relative)
    disc_len: float = 0.5             # discrepancy correlation length in ln E
    xsec_group: str = None            # shared cross-section block: rates = flux * exp(B a), a = params of this group
    xsec_basis: np.ndarray = None     # B: (flux bins, nodes); the SAME function of E at every detector position
    norm: float = 0.0                 # normalisation uncertainty, carried as an explicit nuisance
                                      # parameter "norm:<name>" (NOT as a covariance term: a
                                      # normalisation covariance built from measured values makes a
                                      # least-squares fit scale the model down - Peelle's puzzle)
    resp: object = None               # reconstructed-energy dataset: callable theta -> (R_block, [dR/dtheta_j]),
                                      # R maps ALL true-energy bins of obj to reco bins (mask is then in reco space);
                                      # the cross section multiplies the TRUE-energy rate before smearing
    resp_group: str = None            # local-parameter group of theta (shared by every smeared dataset)

    @property
    def n(self):
        return len(self.y)


def disc_cov(f_full, mask, ndet, amp, length):
    """Smooth relative discrepancy, independent between detector positions."""
    lnE = np.log(np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1]))
    K1 = np.exp(-0.5 * ((lnE[:, None] - lnE[None, :]) / length) ** 2)
    K = np.kron(np.eye(ndet), K1)
    C = amp ** 2 * K * np.outer(f_full, f_full)
    return C[np.ix_(mask, mask)]


class GlobalModel:
    def __init__(self, L, groups):
        """L: field prior Cholesky factor; groups: {name: (flux objects sharing local params, n_local)}."""
        self.L = L
        self.nf = L.shape[0]
        self.off = {}
        o = self.nf
        for g, n in groups.items():
            self.off[g] = (o, n); o += n
        self.npar = o

    def split(self, p):
        d = self.L @ p[:self.nf]
        t = {g: p[a:a + n] for g, (a, n) in self.off.items()}
        return d, t

    def flux(self, obj, group, p):
        d, t = self.split(p)
        return obj.value(d, t[group] if group else np.zeros(0))

    def eval(self, items, p, need_jac=True):
        """items: list of (kind, obj, mask, group[, norm_group, norm_sigma[, xsec_group, xsec_basis]]).
        Returns stacked f (and J)."""
        d, t = self.split(p)
        fs, Js = [], []
        for item in items:
            kind, obj, mask, group = item[:4]
            ngroup, nsig = (item[4], item[5]) if len(item) > 4 else (None, 0.0)
            xgroup, xB = (item[6], item[7]) if len(item) > 6 else (None, None)
            rfun, rgroup = (item[8], item[9]) if len(item) > 8 else (None, None)
            if rfun is not None:
                fs_, J_ = self._eval_smeared(obj, mask, group, ngroup, nsig, xgroup, xB, rfun, rgroup, d, t, need_jac)
                fs.append(fs_)
                if need_jac:
                    Js.append(J_)
                continue
            if kind == "thin":
                fs.append(obj.M @ d)
                if need_jac:
                    J = np.zeros((obj.M.shape[0], self.npar))
                    J[:, :self.nf] = obj.M @ self.L
                    Js.append(J)
                continue
            tg = t[group] if group else np.zeros(0)
            scale = np.exp(nsig * t[ngroup][0]) if ngroup else 1.0
            if xgroup:
                scale = scale * np.exp(xB[mask] @ t[xgroup])
            f = obj.value(d, tg)[mask] * scale
            fs.append(f)
            if need_jac:
                J = np.zeros((int(mask.sum()), self.npar))
                sc = scale[:, None] if np.ndim(scale) else scale
                J[:, :self.nf] = sc * (obj.jac_d(d, tg)[mask] @ self.L)
                if group:
                    a, n = self.off[group]
                    J[:, a:a + n] = sc * obj.jac_t(d, tg)[mask]
                if xgroup:
                    a, n = self.off[xgroup]
                    J[:, a:a + n] = f[:, None] * xB[mask]
                if ngroup:
                    a, _ = self.off[ngroup]
                    J[:, a] = nsig * f
                Js.append(J)
        f = np.concatenate(fs)
        return (f, np.vstack(Js)) if need_jac else f


def _eval_smeared(self, obj, mask, group, ngroup, nsig, xgroup, xB, rfun, rgroup, d, t, need_jac):
    tg = t[group] if group else np.zeros(0)
    ftrue = obj.value(d, tg)
    sx = np.exp(xB @ t[xgroup]) if xgroup else np.ones_like(ftrue)
    g = ftrue * sx
    th = t[rgroup] if rgroup else np.zeros(4)
    Rb, dRb = rfun(th)
    Rm = Rb[mask]
    nscale = np.exp(nsig * t[ngroup][0]) if ngroup else 1.0
    f = (Rm @ g) * nscale
    if not need_jac:
        return f, None
    J = np.zeros((int(mask.sum()), self.npar))
    J[:, :self.nf] = nscale * ((Rm * sx[None, :]) @ obj.jac_d(d, tg)) @ self.L
    if group:
        a, n = self.off[group]
        J[:, a:a + n] = nscale * ((Rm * sx[None, :]) @ obj.jac_t(d, tg))
    if xgroup:
        a, n = self.off[xgroup]
        J[:, a:a + n] = nscale * (Rm @ (g[:, None] * xB))
    if rgroup:
        a, n = self.off[rgroup]
        for j in range(n):
            J[:, a + j] = nscale * (dRb[j][mask] @ g)
    if ngroup:
        a, _ = self.off[ngroup]
        J[:, a] = nsig * f
    return f, J


GlobalModel._eval_smeared = _eval_smeared


@dataclass
class FitResult:
    p: np.ndarray
    J: np.ndarray
    S_inv: np.ndarray
    C: np.ndarray
    chi2: dict
    iters: int
    objective: float
    items: list = dfield(default_factory=list)

    def post_cov_of(self, Jt):
        """Posterior covariance of quantities with Jacobian Jt (in p): Jt (I - J^T S^-1 J) Jt^T."""
        A = Jt @ self.J.T
        return Jt @ Jt.T - A @ self.S_inv @ A.T


def _items(datasets):
    return [(ds.kind, ds.obj, ds.mask, ds.group, f"norm:{ds.name}" if ds.norm > 0 else None, ds.norm,
             ds.xsec_group, ds.xsec_basis) + ((ds.resp, ds.resp_group) if ds.resp is not None else ())
            for ds in datasets]


def build_cov(model, datasets, treatment, f_ref=None):
    tr = TREATMENTS[treatment]
    blocks = []
    p0 = np.zeros(model.npar)
    for ds in datasets:
        C = ds.C_data.copy()
        if ds.kind == "flux":
            if tr["mc"] and ds.C_mc is not None:
                C = C + ds.C_mc
            if tr["disc"] and ds.disc > 0:
                f_full = ds.obj.value(*_dt(model, ds, p0 if f_ref is None else f_ref))
                if ds.resp is not None:
                    f_full = ds.resp(np.zeros(4))[0] @ f_full
                C = C + disc_cov(f_full, ds.mask, ds.obj.ndet, ds.disc, ds.disc_len)
        blocks.append(C)
    n = sum(b.shape[0] for b in blocks)
    Ct = np.zeros((n, n)); o = 0
    for b in blocks:
        k = b.shape[0]; Ct[o:o + k, o:o + k] = b; o += k
    return Ct


def _dt(model, ds, p):
    d, t = model.split(p)
    return d, (t[ds.group] if ds.group else np.zeros(0))


def response_cov(model, datasets, p=None):
    """Diagonal MC variance of the local-parameter responses (prior expectation: fixed, see BeamFlux)."""
    out = []
    for ds in datasets:
        if ds.kind != "flux":
            out.append(np.zeros(ds.n))
        elif ds.resp is not None:
            R0 = ds.resp(np.zeros(4))[0]
            out.append(((R0 ** 2) @ ds.obj.response_var(None, None))[ds.mask])
        else:
            out.append(ds.obj.response_var(None, ds.mask))
    return np.concatenate(out)


def fit(model, datasets, treatment="robust", p_init=None, max_iter=15, tol=1e-3, log=None):
    tr = TREATMENTS[treatment]
    items = _items(datasets)
    y = np.concatenate([ds.y for ds in datasets])
    C0 = build_cov(model, datasets, treatment)
    p_start = np.zeros(model.npar) if (p_init is None or tr["linear"]) else p_init

    # the covariance is FIXED during the fit: no parameter-dependent terms without their log-determinant
    C = C0 + np.diag(response_cov(model, datasets)) if tr["mc"] else C0
    Lc = np.linalg.cholesky(C)

    def objective(p, f):
        r = np.linalg.solve(Lc, y - f)
        return float(r @ r + p @ p)

    p = p_start.copy()
    f, J = model.eval(items, p)
    obj = objective(p, f)
    it = 0
    for it in range(1, (1 if tr["linear"] else max_iter) + 1):
        S = J @ J.T + C
        target = J.T @ np.linalg.solve(S, y - f + J @ p)
        step = target - p
        if tr["linear"]:
            p = target
            break
        lam = 1.0
        while True:
            p_new = p + lam * step
            f_new, J_new = model.eval(items, p_new)
            o_new = objective(p_new, f_new)
            if o_new <= obj + 1e-9 or lam < 1e-3:
                break
            lam *= 0.5
        moved = np.linalg.norm(p_new - p)
        p, f, J, obj = p_new, f_new, J_new, o_new
        if log:
            log(f"      iter {it}: objective {obj:.2f}, |step| {moved:.4f}, lambda {lam}")
        if moved < tol * np.sqrt(model.npar):
            break
    if tr["linear"]:
        # the linear analysis keeps the prior-point Jacobian and predicts linearly
        S = J @ J.T + C
        f_lin = f + J @ p
        obj = objective(p, f_lin)
        fit_f = f_lin
    else:
        S = J @ J.T + C
        fit_f = f
    S_inv = np.linalg.inv(S)
    chi2 = {}
    o = 0
    for ds in datasets:
        r = (y - fit_f)[o:o + ds.n]
        Ci = np.linalg.inv(C[o:o + ds.n, o:o + ds.n])
        chi2[ds.name] = (float(r @ Ci @ r), ds.n)
        o += ds.n
    res = FitResult(p=p, J=J, S_inv=S_inv, C=C, chi2=chi2, iters=it, objective=obj, items=items)
    res.treatment = treatment
    return res


@dataclass
class Target:
    """A prediction: 'bins' (masked flux bins), 'sum' (integral over a mask), 'ratio' (sum/sum), or
    'lincomb' (sum over terms of W @ flux: e.g. the PRISM flux-mismatch residual
    Phi_FD * P_osc - sum_i c_i Phi_ND,i).  For 'lincomb', terms = [(obj, group, W), ...]."""
    name: str
    kind: str
    obj: object
    mask: np.ndarray
    group: str = None
    obj2: object = None
    mask2: np.ndarray = None
    group2: str = None
    truth: object = None           # true value(s), from the 'nature' samples
    C_mc: np.ndarray = None        # MC-statistical covariance of the prediction (masked bins / scalar)
    disc: float = 0.0
    disc_len: float = 0.5
    terms: list = None


def target_eval(model, tg, p, need_jac=True):
    if tg.kind == "lincomb":
        val, J = 0.0, 0.0
        for obj, group, W in tg.terms:
            allb = np.ones(obj.nb, bool)
            out = model.eval([("flux", obj, allb, group)], p, need_jac)
            f, Jf = out if need_jac else (out, None)
            val = val + W @ f
            if need_jac:
                J = J + W @ Jf
        return val, (J if need_jac else None)
    def fj(obj, mask, group):
        out = model.eval([("flux", obj, mask, group)], p, need_jac)
        return out if need_jac else (out, None)
    f1, J1 = fj(tg.obj, tg.mask, tg.group)
    if tg.kind == "bins":
        return f1, J1
    if tg.kind == "sum":
        return np.array([f1.sum()]), (J1.sum(0, keepdims=True) if need_jac else None)
    f2, J2 = fj(tg.obj2, tg.mask2, tg.group2)
    a, b = f1.sum(), f2.sum()
    val = np.array([a / b])
    if not need_jac:
        return val, None
    return val, ((J1.sum(0) * b - J2.sum(0) * a) / b ** 2)[None, :]


def predict(model, res, tg, linear=False):
    """Mean and covariance of a target at the fit result.  linear=True: from the prior-point Jacobian."""
    if linear:
        f0, J0 = target_eval(model, tg, np.zeros(model.npar))
        mean = f0 + J0 @ res.p
        cov = res.post_cov_of(J0)
    else:
        mean, Jt = target_eval(model, tg, res.p)
        cov = res.post_cov_of(Jt)
    if TREATMENTS[res.treatment]["mc"]:
        if tg.C_mc is not None:
            cov = cov + tg.C_mc
        d_, t_ = model.split(res.p)
        if tg.kind == "lincomb":
            cov = cov + np.diag(sum((W ** 2) @ obj.response_var(None, None) for obj, _, W in tg.terms))
            return mean, cov
        rv = tg.obj.response_var(None, tg.mask)
        if tg.kind == "bins":
            cov = cov + np.diag(rv)
        elif tg.kind == "sum":
            cov = cov + np.array([[rv.sum()]])
        else:
            f1 = tg.obj.value(d_, t_[tg.group] if tg.group else np.zeros(0))[tg.mask].sum()
            cov = cov + np.array([[rv.sum() / f1 ** 2 * mean[0] ** 2]])
    if tg.disc > 0 and TREATMENTS[res.treatment]["disc"]:
        d, t = model.split(res.p)
        f_full = tg.obj.value(d, t[tg.group] if tg.group else np.zeros(0))
        Cd = disc_cov(f_full, tg.mask, tg.obj.ndet, tg.disc, tg.disc_len)
        if tg.kind == "bins":
            cov = cov + Cd
        elif tg.kind == "sum":
            cov = cov + np.array([[Cd.sum()]])
        else:
            f1 = f_full[tg.mask].sum()
            cov = cov + np.array([[Cd.sum() / f1 ** 2 * mean[0] ** 2]])
    return mean, cov


def chi2_modes(resid, cov, frac=0.995):
    """chi2 of resid in the leading eigenmodes of cov carrying `frac` of its variance."""
    w, V = np.linalg.eigh(cov)
    o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    w = np.clip(w, 0, None)
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), frac) + 1)
    z = V[:, :k].T @ resid / np.sqrt(w[:k])
    return float(z @ z), k


def loo_predictive(model, datasets, k, treatment, p_init=None):
    """Fit without dataset k; chi2 of dataset k against its posterior-predictive distribution."""
    rest = [ds for i, ds in enumerate(datasets) if i != k]
    res = fit(model, rest, treatment, p_init=p_init)
    ds = datasets[k]
    f, J = model.eval(_items([ds]), res.p)
    cov = res.post_cov_of(J) + build_cov(model, [ds], treatment, f_ref=res.p)
    return chi2_modes(ds.y - f, cov)


def fit_multistart(model, datasets, treatment, starts, **kw):
    """Run fit() from several starting points and keep the best objective.

    Needed for EVEN-symmetric parameters (e.g. a vertical misalignment seen only by detectors displaced
    horizontally): their gradient vanishes at the nominal point, so a Gauss-Newton fit started there never
    leaves it, and the Laplace (Gaussian) error around that saddle is meaningless.  Start points should
    include non-zero values of every even parameter (one sign suffices when a common flip is a symmetry)."""
    best = None
    for p0 in starts:
        res = fit(model, datasets, treatment, p_init=p0, **kw)
        res.start = p0
        if best is None or res.objective < best.objective:
            best = res
    return best


# ------------------------------------------------------------------ tension diagnostics
def full_cov(model, datasets, treatment="robust"):
    """The fixed likelihood covariance fit() uses for these datasets."""
    C = build_cov(model, datasets, treatment)
    if TREATMENTS[treatment]["mc"]:
        C = C + np.diag(response_cov(model, datasets))
    return C


def projected_chi2(r, C_pred, C_prior_pred, rho_min=2.0):
    """chi2 of residual r restricted to the directions where the conditioning information matters.

    Generalised eigenproblem  C_prior_pred v = rho C_pred v  (V^T C_pred V = I).  rho is the factor by which
    the OTHER information shrinks the predictive variance of this data along v.  rho ~ 1: the other data
    say nothing there that this data's own noise does not swamp (no test possible); rho >> 1: both
    constrain it - the shared directions whose number is the Maltoni-Schwetz parameter-goodness-of-fit dof.
    Under a linear-Gaussian null, z = V^T r ~ N(0, I) exactly, so chi2 over the kept modes ~ chi2_k.
    Returns (chi2_projected, k, chi2_full, n)."""
    from scipy.linalg import eigh
    Cp = 0.5 * (C_pred + C_pred.T)
    rho, V = eigh(0.5 * (C_prior_pred + C_prior_pred.T), Cp)
    keep = rho > rho_min
    z = V[:, keep].T @ r
    full = float(r @ np.linalg.solve(Cp, r))
    return float(z @ z), int(keep.sum()), full, len(r)


def loo_linear(model, res, datasets, rho_min=2.0):
    """Leave-one-out predictive chi2 of every dataset, from ONE fit (linearised at its optimum).

    For y ~ N(m, S) with S = J J^T + C (linear model, unit prior), the predictive of block k given the
    others has residual  (S^-1)_kk^-1 (S^-1 y~)_k  and covariance  (S^-1)_kk^-1,  with y~ = y - f(p*) + J p*.
    Exact for a linear-Gaussian model; checked against refits in hpmisspec.py.
    Returns {name: projected_chi2(...)} (prior predictive of block k: C_k + J_k J_k^T)."""
    y = np.concatenate([ds.y for ds in datasets])
    f = model.eval(res.items, res.p, need_jac=False)
    a = res.S_inv @ (y - f + res.J @ res.p)
    out, o = {}, 0
    for ds in datasets:
        sl = slice(o, o + ds.n)
        Pk = np.linalg.inv(res.S_inv[sl, sl])
        r = Pk @ a[sl]
        Jk = res.J[sl]
        out[ds.name] = projected_chi2(r, Pk, res.C[sl, sl] + Jk @ Jk.T, rho_min)
        o += ds.n
    return out


def predictive_tension(model, res_a, datasets_b, treatment="robust", rho_min=2.0):
    """Parameter-goodness-of-fit-like tension between the posterior of fit A and the data of group B:
    residual of B at A's optimum against the predictive  J_B Sigma_A J_B^T + C_B,  projected on the
    directions A actually constrains for B (see projected_chi2).  Returns projected_chi2(...)."""
    items = _items(datasets_b)
    y = np.concatenate([ds.y for ds in datasets_b])
    f, J = model.eval(items, res_a.p)
    C = full_cov(model, datasets_b, treatment)
    return projected_chi2(y - f, res_a.post_cov_of(J) + C, J @ J.T + C, rho_min)


def median_z(chi2_asimov, k):
    """Median significance (one-sided Gaussian z) of a chi2 test with k dof whose Asimov value is the
    non-centrality: the p-value of the median of the non-central chi2(k, lambda) distribution."""
    from scipy import stats
    if k <= 0:
        return 0.0
    lam = max(float(chi2_asimov), 0.0)
    med = stats.ncx2.median(k, lam) if lam > 1e-9 else stats.chi2.median(k)
    p = stats.chi2.sf(med, k)
    return float(stats.norm.isf(max(p, 1e-300)))
