"""Toy hadron-production layer.

Plays three roles:
  * the *base* MC model ("Geant4"), used to generate the target-stage sample;
  * the *truth* model ("nature"), used only to make NA61-like pseudo-data;
  * the nuisance model nu: NA61 bins (thrown from their covariance or moved
    along eigenvectors) plus explicit uncovered-phase-space parameters.

Everything is in (xF, pT), because that is where thin-target data scale
between beam energies.  The kernel downstream never sees xF or pT.
"""
from __future__ import annotations

import numpy as np

SPECIES = ("pip", "kp")
MASS = {"pip": 0.13957, "kp": 0.49368}
CTAU = {"pip": 7.8045, "kp": 3.712}   # metres
BR_MUNU = {"pip": 0.9999, "kp": 0.6356}
M_MU = 0.10566

P_BEAM = 120.0  # GeV/c

# ---------------------------------------------------------------- models
class XFPTModel:
    """d2N/dxF dpT = mult * norm * (1-xF)^a exp(-b xF) pT exp(-pT / (T0 (1 + t1 xF)))"""

    XF_EDGES = np.linspace(0.0, 1.0, 201)
    PT_EDGES = np.linspace(0.0, 2.0, 201)

    def __init__(self, a, b, T0, t1, mult):
        self.a, self.b, self.T0, self.t1, self.mult = a, b, T0, t1, mult
        xc = 0.5 * (self.XF_EDGES[1:] + self.XF_EDGES[:-1])
        pc = 0.5 * (self.PT_EDGES[1:] + self.PT_EDGES[:-1])
        X, P = np.meshgrid(xc, pc, indexing="ij")
        raw = self._shape(X, P)
        cell = np.diff(self.XF_EDGES)[0] * np.diff(self.PT_EDGES)[0]
        self._norm = mult / (raw.sum() * cell)
        self._cellw = raw * self._norm * cell          # expected yield per fine cell
        self._cdf = np.cumsum(self._cellw.ravel())
        self._cdf /= self._cdf[-1]

    def _shape(self, xf, pt):
        return (1 - xf) ** self.a * np.exp(-self.b * xf) * pt * np.exp(-pt / (self.T0 * (1 + self.t1 * xf)))

    def density(self, xf, pt):
        return self._norm * self._shape(xf, pt)

    def sample(self, n, rng):
        idx = np.searchsorted(self._cdf, rng.random(n))
        ix, ip = np.unravel_index(idx, self._cellw.shape)
        dx = np.diff(self.XF_EDGES)[0]
        dp = np.diff(self.PT_EDGES)[0]
        xf = self.XF_EDGES[ix] + dx * rng.random(n)
        pt = self.PT_EDGES[ip] + dp * rng.random(n)
        return xf, pt

    def bin_integrals(self, xf_edges, pt_edges):
        """Expected yield in coarse bins (numerical, on the fine grid)."""
        xc = 0.5 * (self.XF_EDGES[1:] + self.XF_EDGES[:-1])
        pc = 0.5 * (self.PT_EDGES[1:] + self.PT_EDGES[:-1])
        ix = np.digitize(xc, xf_edges) - 1
        ip = np.digitize(pc, pt_edges) - 1
        out = np.zeros((len(xf_edges) - 1, len(pt_edges) - 1))
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = self._cellw[np.ix_(ix == i, ip == j)].sum()
        return out


BASE = {  # what the simulation was generated with
    "pip": XFPTModel(a=3.0, b=1.0, T0=0.16, t1=0.5, mult=1.6),
    "kp": XFPTModel(a=2.5, b=1.0, T0=0.20, t1=0.5, mult=0.18),
}
TRUTH = {  # "nature"; only used to make pseudo-data and pseudo-truth
    "pip": XFPTModel(a=3.4, b=0.7, T0=0.17, t1=0.4, mult=1.7),
    "kp": XFPTModel(a=2.8, b=0.9, T0=0.21, t1=0.4, mult=0.21),
}

# ------------------------------------------------------ NA61 pseudo-data
NA61_XF = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
NA61_PT = np.array([0.0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00])
NB_SP = (len(NA61_XF) - 1) * (len(NA61_PT) - 1)
NB = NB_SP * len(SPECIES)

# uncovered-phase-space parameters (index -> meaning, prior 1 sigma)
UNCOV = [
    ("pip xF>=0.5", 0.40), ("pip pT>=1.0", 0.40),
    ("kp xF>=0.5", 0.40), ("kp pT>=1.0", 0.40),
    ("tertiary xF<0.1", 0.40), ("tertiary 0.1<=xF<0.3", 0.40), ("tertiary xF>=0.3", 0.40),
    ("sigma_inel(pi C) scale", 0.05),
]
NU = len(UNCOV)
SIG_ABS = 7  # index of the absorption-scale parameter


def make_na61(seed=61):
    """Pseudo-measurement of the TRUTH model with a realistic covariance.

    Returns dict with central values d (NB,), covariance C (NB,NB),
    base-MC bin yields mc (NB,).
    """
    rng = np.random.default_rng(seed)
    truth, mc, xc_all, pc_all, sp_all = [], [], [], [], []
    xc = 0.5 * (NA61_XF[1:] + NA61_XF[:-1])
    pc = 0.5 * (NA61_PT[1:] + NA61_PT[:-1])
    X, P = np.meshgrid(xc, pc, indexing="ij")
    for k, s in enumerate(SPECIES):
        truth.append(TRUTH[s].bin_integrals(NA61_XF, NA61_PT).ravel())
        mc.append(BASE[s].bin_integrals(NA61_XF, NA61_PT).ravel())
        xc_all.append(X.ravel()); pc_all.append(P.ravel()); sp_all.append(np.full(X.size, k))
    truth = np.concatenate(truth); mc = np.concatenate(mc)
    xcb = np.concatenate(xc_all); pcb = np.concatenate(pc_all); spb = np.concatenate(sp_all)

    # statistical: ~2% at the busiest pion bin, scaling as 1/sqrt(N); kaons x3
    rel_stat = np.empty(NB)
    for k in range(len(SPECIES)):
        m = spb == k
        rel = 0.02 * np.sqrt(truth[m].max() / truth[m])
        rel_stat[m] = np.minimum(rel * (3.0 if k == 1 else 1.0), 0.35)
    C = np.diag((rel_stat * truth) ** 2)
    # normalisation: 2.5% fully correlated over everything
    v = 0.025 * truth
    C += np.outer(v, v)
    # xF tilt (acceptance): 3% x (xF-0.25)/0.25, fully correlated
    v = 0.03 * (xcb - 0.25) / 0.25 * truth
    C += np.outer(v, v)
    # pT-dependent PID, correlated within a species, 2% (pions) / 5% (kaons)
    for k, amp in enumerate((0.02, 0.05)):
        v = np.where(spb == k, amp * (pcb - 0.4) / 0.4 * truth, 0.0)
        C += np.outer(v, v)
    L = np.linalg.cholesky(C)
    d = truth + L @ rng.standard_normal(NB)  # one realisation = "the published data"
    return dict(d=d, C=C, mc=mc, truth=truth, xc=xcb, pc=pcb, sp=spb)


# -------------------------------------------------------- nuisance model
class HPModel:
    """Maps a nuisance point to per-hadron weights.

    A nuisance point is (d, u): d = NA61 bin values (NB,), u = uncovered
    parameters in units of their prior sigma (NU,).  Nominal = (d_meas, 0).
    """

    def __init__(self, na61):
        self.na = na61
        self.d0 = na61["d"].copy()
        self.C = na61["C"]
        self.mc = na61["mc"]
        self.L = np.linalg.cholesky(self.C)
        rel = self.C / np.outer(self.d0, self.d0)
        self.Lrel = np.linalg.cholesky(rel + 1e-12 * np.eye(NB))
        w, V = np.linalg.eigh(self.C)
        order = np.argsort(w)[::-1]
        self.eig_val, self.eig_vec = w[order], V[:, order]

    # -- nuisance points
    def nominal(self):
        return self.d0.copy(), np.zeros(NU)

    def throw(self, rng, kind="gauss", uncovered=True):
        z = rng.standard_normal(NB)
        if kind == "gauss":
            d = self.d0 + self.L @ z
        elif kind == "lognormal":
            # same relative covariance, positive by construction
            g = self.Lrel @ z
            var = np.einsum("ij,ij->i", self.Lrel, self.Lrel)
            d = self.d0 * np.exp(g - 0.5 * var)
        else:
            raise ValueError(kind)
        u = rng.standard_normal(NU) if uncovered else np.zeros(NU)
        return d, u

    def eigen_shift(self, k, n_sigma=1.0):
        d = self.d0 + n_sigma * np.sqrt(self.eig_val[k]) * self.eig_vec[:, k]
        return d, np.zeros(NU)

    def uncov_shift(self, k, n_sigma=1.0):
        u = np.zeros(NU); u[k] = n_sigma
        return self.d0.copy(), u

    # -- weights
    def weights(self, hadrons, point):
        """Per-target-exit-hadron weight relative to the base MC."""
        d, u = point
        ratio = d / self.mc                         # data / MC per NA61 bin
        h = hadrons
        w = np.ones(h["n"])
        # primary production vertex (for tertiaries: the parent's vertex)
        cov = h["pbin"] >= 0
        w[cov] *= ratio[h["pbin"][cov]]
        unc = h["preg"] >= 0
        sig = np.array([s for _, s in UNCOV])
        w[unc] *= 1.0 + sig[h["preg"][unc]] * u[h["preg"][unc]]
        # tertiary production vertex: no data -> uncovered parameter
        ter = h["treg"] >= 0
        w[ter] *= 1.0 + sig[4 + h["treg"][ter]] * u[4 + h["treg"][ter]]
        # attenuation: survival of the exiting hadron, or interaction of the parent
        s = 1.0 + sig[SIG_ABS] * u[SIG_ABS]
        w *= np.exp(-(s - 1.0) * h["ell"] / h["lam"])
        w[ter] *= s
        return np.clip(w, 0.0, None)


def na61_bin(xf, pt, sp):
    """NA61 bin index for (xF, pT, species) or -1 if outside coverage; and the uncovered region."""
    ix = np.digitize(xf, NA61_XF) - 1
    ip = np.digitize(pt, NA61_PT) - 1
    inside = (ix >= 0) & (ix < len(NA61_XF) - 1) & (ip >= 0) & (ip < len(NA61_PT) - 1)
    b = np.where(inside, sp * NB_SP + ix * (len(NA61_PT) - 1) + ip, -1)
    reg = np.where(inside, -1, np.where(xf >= NA61_XF[-1], 2 * sp, 2 * sp + 1))
    return b, reg


# ------------------------------------------------------------ pseudo-truth
TRUTH_TERT = np.array([1.15, 1.00, 0.85])  # nature vs base MC in the uncovered tertiary regions
TRUTH_SIG_SCALE = 1.03                      # nature vs base MC secondary cross section


def truth_weights(h):
    """Per-hadron weight that turns the base MC into 'nature' (for coverage / pull tests)."""
    w = np.ones(h["n"])
    for k, s in enumerate(SPECIES):
        m = h["sp"] == k
        w[m] = TRUTH[s].density(h["pxf"][m], h["ppt"][m]) / BASE[s].density(h["pxf"][m], h["ppt"][m])
    ter = h["treg"] >= 0
    w[ter] *= TRUTH_TERT[h["treg"][ter]] * TRUTH_SIG_SCALE
    w *= np.exp(-(TRUTH_SIG_SCALE - 1.0) * h["ell"] / h["lam"])
    return w
