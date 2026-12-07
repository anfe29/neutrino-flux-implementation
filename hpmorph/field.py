"""The shared hadron-production field: the one object every flux depends on.

Universal kinematic space
    production  z  = (channel, x, pT, ln E_inc, ln A)      channel: p->pi+, p->K+, pi+->pi+
    absorption  z' = (projectile, ln E, ln A)              projectile: p, pi, K
Field
    delta(z)   = ln f_true(z) - ln f_base(z)                (relative change of the production yield)
    delta'(z') = ln sigma_true(z') - ln sigma_base(z')     (relative change of the inelastic cross section)
Parametrisation
    piecewise constant in x and pT cells, linear in ln E between nodes, one node per nucleus.
    A record's weight is exp(sum over its ancestry vertices of the interpolated field) times an
    absorption factor, so ln W is LINEAR in the production field: footprints are exact Jacobians.
Prior
    Gaussian process: sigma^2 * K_ch (x) K_x (x) K_pT (x) K_lnE (x) K_lnA  +  nugget.
    The ln E and ln A correlation lengths encode how well knowledge transfers between energies
    (Feynman scaling and its violation) and nuclei (A-scaling); they are FITTED to multi-energy,
    multi-nucleus thin-target data, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dfield

import numpy as np
import scipy.sparse as sp

from .hadprod import BASE, TRUTH

# --------------------------------------------------------------------- grid
CHANNELS = ("p->pi+", "p->K+", "pi+->pi+")
CH_SPECIES = ("pip", "kp", "pip")           # product species of each channel (for base shapes)
X_EDGES = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0])
PT_EDGES = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.90, 2.5])
E_NODES = np.array([6.0, 15.0, 40.0, 120.0, 350.0, 1000.0, 3000.0])      # GeV
A_NODES = np.array([12.0, 14.5])                                         # carbon, air
A_NAMES = ("C", "air")
NCH, NX, NPT, NEn, NA = len(CHANNELS), len(X_EDGES) - 1, len(PT_EDGES) - 1, len(E_NODES), len(A_NODES)
N_PROD = NCH * NX * NPT * NEn * NA
ABS_PROJ = ("p", "pi", "K")
N_ABS = len(ABS_PROJ) * NEn * NA
N_FIELD = N_PROD + N_ABS
LNE = np.log(E_NODES)
XC = 0.5 * (X_EDGES[1:] + X_EDGES[:-1])
PTC = 0.5 * (PT_EDGES[1:] + PT_EDGES[:-1])


def a_index(A):
    return int(np.argmin(np.abs(A_NODES - A)))


def e_interp(E):
    """Linear interpolation in ln E between nodes (clamped): (j, w_j, w_j+1)."""
    u = np.clip(np.log(np.maximum(E, 1e-3)), LNE[0], LNE[-1])
    j = np.clip(np.searchsorted(LNE, u) - 1, 0, NEn - 2)
    t = (u - LNE[j]) / (LNE[j + 1] - LNE[j])
    return j, 1.0 - t, t


def prod_cell(ch, ix, ipt, ie, ia):
    return (((ch * NX + ix) * NPT + ipt) * NEn + ie) * NA + ia


def abs_cell(proj, ie, ia):
    return N_PROD + (proj * NEn + ie) * NA + ia


def prod_entries(ch, x, pt, E, ia):
    """Sparse entries (cols, vals) for production vertices; two per vertex (ln E interpolation)."""
    ix = np.clip(np.digitize(x, X_EDGES) - 1, 0, NX - 1)
    ip = np.clip(np.digitize(pt, PT_EDGES) - 1, 0, NPT - 1)
    j, w0, w1 = e_interp(E)
    c0 = prod_cell(ch, ix, ip, j, ia)
    c1 = prod_cell(ch, ix, ip, j + 1, ia)
    return c0, c1, w0, w1


def abs_entries(proj, E, ia):
    j, w0, w1 = e_interp(E)
    return abs_cell(proj, j, ia), abs_cell(proj, j + 1, ia), w0, w1


# ------------------------------------------------------------ ancestry matrices
@dataclass
class RawVertices:
    """The same ancestry as plain kinematics, so any continuous model (e.g. 'nature') can be evaluated."""
    prod: list           # (rows, ch, x, pt, E, ia)
    inter: list          # (rows, proj, E, ia, count)
    path: list           # (rows, proj, E, ia, L)


@dataclass
class Ancestry:
    """Per-record ancestry in matrix form.

    lnW(delta) = (P + Nint) @ delta - Npath @ (exp(delta) - 1)
      P     production vertices (interpolation weights on production cells)
      Nint  number of inelastic interactions of each projectile class (absorption cells)
      Npath path length / interaction length travelled (absorption cells)
    """
    P: sp.csr_matrix
    Nint: sp.csr_matrix
    Npath: sp.csr_matrix
    raw: RawVertices = None

    @property
    def n(self):
        return self.P.shape[0]

    def lnW(self, d):
        return (self.P @ d) + (self.Nint @ d) - (self.Npath @ np.expm1(d))

    def dlnW(self, d):
        """Sparse (records x N_FIELD) derivative of lnW."""
        return (self.P + self.Nint - self.Npath.multiply(np.exp(d)[None, :])).tocsr()


class AncestryBuilder:
    def __init__(self, n):
        self.n = n
        self.rows = {"P": [], "Nint": [], "Npath": []}
        self.cols = {"P": [], "Nint": [], "Npath": []}
        self.vals = {"P": [], "Nint": [], "Npath": []}
        self.raw = RawVertices([], [], [])

    def _add(self, key, rows, c0, c1, w0, w1, scale=1.0):
        rows = np.asarray(rows)
        s = np.broadcast_to(np.asarray(scale, float), rows.shape)
        self.rows[key] += [rows, rows]
        self.cols[key] += [np.asarray(c0), np.asarray(c1)]
        self.vals[key] += [w0 * s, w1 * s]

    def production(self, rows, ch, x, pt, E, ia):
        self._add("P", rows, *prod_entries(ch, x, pt, E, ia))
        self.raw.prod.append((np.asarray(rows), ch, np.asarray(x), np.asarray(pt), np.asarray(E), ia))

    def interaction(self, rows, proj, E, ia, count=1.0):
        self._add("Nint", rows, *abs_entries(proj, E, ia), scale=count)
        self.raw.inter.append((np.asarray(rows), proj, np.asarray(E), ia, count))

    def path(self, rows, proj, E, ia, L):
        self._add("Npath", rows, *abs_entries(proj, E, ia), scale=L)
        self.raw.path.append((np.asarray(rows), proj, np.asarray(E), ia, np.asarray(L)))

    def build(self):
        mats = {}
        for k in self.rows:
            if self.rows[k]:
                r = np.concatenate(self.rows[k]); c = np.concatenate(self.cols[k]); v = np.concatenate(self.vals[k])
            else:
                r = c = np.zeros(0, int); v = np.zeros(0)
            mats[k] = sp.csr_matrix((v, (r, c)), shape=(self.n, N_FIELD))
        return Ancestry(mats["P"], mats["Nint"], mats["Npath"], self.raw)


# ------------------------------------------------------------------ "nature"
# Nature differs from the base model in shape (as before), and ALSO breaks the base model's
# Feynman scaling and A-independence.  The field must learn this from data at several energies
# and nuclei; nothing in the fit knows these functional forms.
NATURE_ABS = {"p": -0.02, "pi": 0.03, "K": 0.02}       # ln(sigma_true / sigma_base)

# Misspecification hooks: extra terms added to ln(nature/base), each a callable (ch, x, pt, E, A) -> array.
# Used to put nature OUTSIDE what the prior expects (structure in uncovered phase space, wrong transfer
# between energies or nuclei).  Rebuild the thin-target library and the nature weights after changing it.
NATURE_EXTRA = []


def ln_r_nature(ch, x, pt, E, A):
    if np.ndim(ch) > 0:                                  # per-vertex channels
        ch = np.asarray(ch); out = np.zeros(ch.shape)
        E = np.broadcast_to(E, ch.shape)
        for c in np.unique(ch):
            m = ch == c
            out[m] = ln_r_nature(int(c), np.asarray(x)[m], np.asarray(pt)[m], E[m], A)
        return out
    x = np.asarray(x, float); pt = np.asarray(pt, float)
    s = CH_SPECIES[ch]
    shape = np.log(TRUTH[s].density(x, pt) / BASE[s].density(x, pt))
    if ch == 2:
        shape = 0.5 * shape + 0.10 - 0.25 * x                      # pion beams differ from proton beams
    bE = {0: 0.04 - 0.15 * x, 1: 0.08 - 0.10 * x, 2: 0.03 - 0.12 * x}[ch]   # scaling violation
    bA = 0.04 - 0.20 * x                                            # forward suppression on heavier nuclei
    out = shape + bE * np.log(E / 120.0) + bA * np.log(A / 12.0)
    for extra in NATURE_EXTRA:
        out = out + extra(ch, x, pt, E, A)
    return out


def nature_lnW(anc: Ancestry):
    """ln(weight) that turns the base model into 'nature', evaluated vertex by vertex with the
    CONTINUOUS nature functions (so nature is not exactly representable by the cell field)."""
    lw = np.zeros(anc.n)
    for rows, ch, x, pt, E, ia in anc.raw.prod:
        np.add.at(lw, rows, ln_r_nature(ch, x, pt, E, A_NODES[ia]))
    for rows, proj, E, ia, count in anc.raw.inter:
        np.add.at(lw, rows, count * NATURE_ABS[ABS_PROJ[proj]])
    for rows, proj, E, ia, L in anc.raw.path:
        np.add.at(lw, rows, -np.expm1(NATURE_ABS[ABS_PROJ[proj]]) * L)
    return lw


# ---------------------------------------------------------------- the prior
@dataclass
class Hyper:
    sigma: float = 0.25        # amplitude of delta (relative yield)
    lx: float = 0.15           # correlation length in x
    lpt: float = 0.25          # ... in pT (GeV)
    lE: float = 1.5            # ... in ln E
    lA: float = 0.5            # ... in ln A
    rho_ch: float = 0.3        # correlation between channels
    nugget: float = 0.05       # independent per-cell part (unresolved structure)
    sigma_abs: float = 0.05    # absorption field amplitude
    lE_abs: float = 2.0

    def vec(self):
        return np.array([self.sigma, self.lx, self.lpt, self.lE, self.lA, self.rho_ch, self.nugget])

    @staticmethod
    def from_vec(v, base=None):
        b = base or Hyper()
        return Hyper(*v, sigma_abs=b.sigma_abs, lE_abs=b.lE_abs)


def _se(c, l):
    d = c[:, None] - c[None, :]
    return np.exp(-0.5 * (d / l) ** 2)


def prior_cov(h: Hyper):
    """Dense prior covariance over the whole field (production then absorption)."""
    Kch = np.full((NCH, NCH), h.rho_ch); np.fill_diagonal(Kch, 1.0)
    Kp = h.sigma ** 2 * np.kron(Kch, np.kron(_se(XC, h.lx), np.kron(_se(PTC, h.lpt),
                                np.kron(_se(LNE, h.lE), _se(np.log(A_NODES), h.lA)))))
    Kp[np.diag_indices_from(Kp)] += h.nugget ** 2
    Ka = h.sigma_abs ** 2 * np.kron(np.eye(len(ABS_PROJ)), np.kron(_se(LNE, h.lE_abs), _se(np.log(A_NODES), 0.5)))
    K = np.zeros((N_FIELD, N_FIELD))
    K[:N_PROD, :N_PROD] = Kp
    K[N_PROD:, N_PROD:] = Ka
    return K


def prior_sqrt(h: Hyper):
    K = prior_cov(h)
    return np.linalg.cholesky(K + 1e-10 * np.eye(N_FIELD))


# --------------------------------------------------------- thin-target data
@dataclass
class ThinTarget:
    name: str
    ch: int
    E: float
    A: float
    xmax: float
    ptmax: float
    stat: float          # relative stat error of the busiest bin
    norm: float
    tilt: float
    in_fit: bool = True
    y: np.ndarray = dfield(default=None)        # measured ln(d / base)
    truth: np.ndarray = dfield(default=None)    # exact ln(nature / base) per bin
    C: np.ndarray = dfield(default=None)        # covariance of y
    M: sp.csr_matrix = dfield(default=None)     # y_model = M @ delta
    xc: np.ndarray = dfield(default=None)       # x_F and pT centre of each measured bin
    ptc: np.ndarray = dfield(default=None)

    def corrupted(self, dy=None, C_quoted=None):
        """Copy whose MEASUREMENT is wrong: y and truth-based Asimov value shifted by dy (ln units), and/or
        a quoted covariance that differs from the true one.  'truth' (nature) is untouched; the shifted
        Asimov measurement is stored in y_asimov."""
        from dataclasses import replace
        dy = np.zeros(len(self.y)) if dy is None else np.asarray(dy, float)
        c = replace(self, y=self.y + dy, C=self.C if C_quoted is None else C_quoted)
        c.y_asimov = self.truth + dy
        c.C_true = self.C
        return c


def _bin_integrals(ch, E, A):
    """Base and nature yields in every (x, pT) cell at (E, A), integrated on the fine grid."""
    s = CH_SPECIES[ch]
    m = BASE[s]
    xc = 0.5 * (m.XF_EDGES[1:] + m.XF_EDGES[:-1])
    pc = 0.5 * (m.PT_EDGES[1:] + m.PT_EDGES[:-1])
    X, P = np.meshgrid(xc, pc, indexing="ij")
    base = m._cellw
    nat = base * np.exp(ln_r_nature(ch, X, P, E, A))
    ix = np.clip(np.digitize(xc, X_EDGES) - 1, 0, NX - 1)
    ip = np.clip(np.digitize(pc, PT_EDGES) - 1, 0, NPT - 1)
    B = np.zeros((NX, NPT)); Nt = np.zeros((NX, NPT))
    np.add.at(B, (ix[:, None].repeat(len(pc), 1), ip[None, :].repeat(len(xc), 0)), base)
    np.add.at(Nt, (ix[:, None].repeat(len(pc), 1), ip[None, :].repeat(len(xc), 0)), nat)
    return B, Nt


def make_thin_library(seed=61):
    """Pseudo thin-target library spanning energies and nuclei (names say which real data they mimic)."""
    lib = [
        ThinTarget("HARP-like p+N2 12 GeV", 0, 12.0, 14.5, 0.5, 0.6, 0.04, 0.04, 0.03),
        ThinTarget("NA61-like p+C 31 GeV (pi)", 0, 31.0, 12.0, 0.5, 0.9, 0.02, 0.025, 0.03),
        ThinTarget("NA61-like p+C 31 GeV (K)", 1, 31.0, 12.0, 0.4, 0.9, 0.06, 0.025, 0.03),
        ThinTarget("NA61-like p+C 120 GeV (pi)", 0, 120.0, 12.0, 0.5, 0.9, 0.02, 0.025, 0.03),
        ThinTarget("NA61-like p+C 120 GeV (K)", 1, 120.0, 12.0, 0.4, 0.9, 0.06, 0.025, 0.03),
        ThinTarget("NA49-like p+C 158 GeV (pi)", 0, 158.0, 12.0, 0.5, 0.9, 0.02, 0.03, 0.03),
        ThinTarget("NA61-like pi+C 60 GeV", 2, 60.0, 12.0, 0.5, 0.9, 0.03, 0.03, 0.03),
        # held out: used only to test transfer to an energy / nucleus nobody measured in the fit
        ThinTarget("held-out p+air 20 GeV (pi)", 0, 20.0, 14.5, 0.5, 0.9, 0.02, 0.025, 0.03, in_fit=False),
        ThinTarget("held-out p+air 300 GeV (pi)", 0, 300.0, 14.5, 0.5, 0.9, 0.02, 0.025, 0.03, in_fit=False),
    ]
    rng = np.random.default_rng(seed)
    for t in lib:
        B, Nt = _bin_integrals(t.ch, t.E, t.A)
        cells = [(i, j) for i in range(NX) for j in range(NPT)
                 if X_EDGES[i + 1] <= t.xmax + 1e-9 and PT_EDGES[j + 1] <= t.ptmax + 1e-9 and B[i, j] > 0]
        b = np.array([B[i, j] for i, j in cells]); nt = np.array([Nt[i, j] for i, j in cells])
        xc = np.array([XC[i] for i, _ in cells])
        rel_stat = np.minimum(t.stat * np.sqrt(b.max() / b), 0.4)
        C = np.diag(rel_stat ** 2) + t.norm ** 2 + np.outer(t.tilt * (xc - 0.25) / 0.25, t.tilt * (xc - 0.25) / 0.25)
        t.truth = np.log(nt / b)
        t.y = t.truth + np.linalg.cholesky(C) @ rng.standard_normal(len(b))
        t.C = C
        t.xc = xc
        t.ptc = np.array([PTC[k] for _, k in cells])
        ia = a_index(t.A)
        rows, cols, vals = [], [], []
        j, w0, w1 = e_interp(np.array([t.E]))
        for r, (i, k) in enumerate(cells):
            rows += [r, r]
            cols += [prod_cell(t.ch, i, k, j[0], ia), prod_cell(t.ch, i, k, j[0] + 1, ia)]
            vals += [w0[0], w1[0]]
        t.M = sp.csr_matrix((vals, (rows, cols)), shape=(len(b), N_FIELD))
    return lib


def fit_hyper(lib, h0: Hyper = Hyper(), bounds=None, hessian=True):
    """Type-II maximum likelihood of the scaling hyperparameters on the thin-target data in the fit."""
    from scipy.optimize import minimize
    use = [t for t in lib if t.in_fit]
    M = sp.vstack([t.M for t in use]).tocsr()[:, :N_PROD]
    y = np.concatenate([t.y for t in use])
    C = np.zeros((len(y), len(y)))
    o = 0
    for t in use:
        n = len(t.y); C[o:o + n, o:o + n] = t.C; o += n
    bounds = bounds or [(0.03, 1.0), (0.03, 1.0), (0.05, 2.0), (0.2, 6.0), (0.05, 3.0), (0.0, 0.95), (0.005, 0.3)]

    def nll(logv):
        v = np.exp(logv)
        v[5] = min(v[5], 0.95)
        Kp = prior_cov(Hyper.from_vec(v, h0))[:N_PROD, :N_PROD]
        S = (M @ Kp) @ M.T + C
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 1e10
        z = np.linalg.solve(L, y)
        return 0.5 * z @ z + np.log(np.diag(L)).sum()

    x0 = np.log(np.clip(h0.vec(), 1e-3, None))
    lb = np.log([b[0] if b[0] > 0 else 1e-3 for b in bounds]); ub = np.log([b[1] for b in bounds])
    res = minimize(nll, x0, method="L-BFGS-B", bounds=list(zip(lb, ub)))
    v = np.exp(res.x)
    if not hessian:
        return Hyper.from_vec(v, h0), res, None
    # curvature-based uncertainty on log-hyperparameters (finite differences)
    H = np.zeros((7, 7)); eps = 0.05
    f0 = res.fun
    for i in range(7):
        for j in range(i, 7):
            ei = np.zeros(7); ej = np.zeros(7); ei[i] = eps; ej[j] = eps
            fpp = nll(res.x + ei + ej); fpm = nll(res.x + ei - ej); fmp = nll(res.x - ei + ej); fmm = nll(res.x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    try:
        cov_log = np.linalg.inv(H + 1e-9 * np.eye(7))
    except np.linalg.LinAlgError:
        cov_log = np.full((7, 7), np.nan)
    return Hyper.from_vec(v, h0), res, cov_log
