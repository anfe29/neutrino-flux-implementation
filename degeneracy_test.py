"""Flux first, but cross-section safe: does a flux-only fit absorb cross-section effects?

Near-detector data are EVENT RATES:  N(E, x) = sigma_true(E) * Phi_nature(E, x)   (sigma independent of position:
the DUNE-PRISM premise).  sigma_true has an energy tilt and a bump; nothing in the flux model can produce it
exactly, but flux parameters can try.

Fit variants (same data):
  F    flux parameters only                                  -> what a flux-only fit absorbs
  X    + cross-section-agnostic block: ln sigma(E) = B(E) a, a free spline (9 nodes, prior 30%),
       the SAME at every off-axis position
  XC   X + a nu-e-like standard candle: on-axis flux in 4 energy bins, known cross section (4% per bin, 3% norm)
Truth variants: sigma_true = 1 ("none") and distorted ("tilt+bump").

Targets (what PRISM needs from the flux): far-detector flux 1-5 GeV, far/near ratio, far-detector bins, and the
PRISM flux-mismatch residual  R(E) = Phi_FD(E) P_osc(E) - sum_i c_i Phi_ND,i(E)  with c fixed from the nominal model.

Usage:  python -I degeneracy_test.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

np.seterr(all="ignore")

from hpmorph import beamline as bl  # noqa: E402
from hpmorph import field as fd  # noqa: E402
from hpmorph import flux_models as fm  # noqa: E402
from hpmorph import globalfit as gf  # noqa: E402
from hpmorph import target  # noqa: E402

FAST = "--fast" in sys.argv
N = 40_000 if FAST else 150_000
COPIES = 2 if FAST else 3
N_PE = 4 if FAST else 15
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "degeneracy")
os.makedirs(OUT, exist_ok=True)
log, R = [], {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
LNE = np.log(EC)
GRID = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
SCALE = np.array([np.hypot(0.005, 0.003), np.hypot(0.0010, 0.0003), np.hypot(0.005, 0.001)])
TH_TRUE = np.array([0.997, -0.0006, 0.003])
FDG = bl.Geometry(name="LBNF-like FD", z_det=1.3e6, det_x=(0.0,))
z = np.zeros(fd.N_FIELD)

# ---------------------------------------------------------------- cross-section block
X_NODES = np.log([0.3, 0.5, 0.8, 1.3, 2.0, 3.0, 5.0, 8.0, 12.0])
X_PRIOR = 0.30


def xsec_basis_1d():
    u = np.clip(LNE, X_NODES[0], X_NODES[-1])
    B = np.zeros((bl.NE, len(X_NODES)))
    j = np.clip(np.searchsorted(X_NODES, u) - 1, 0, len(X_NODES) - 2)
    t = (u - X_NODES[j]) / (X_NODES[j + 1] - X_NODES[j])
    B[np.arange(bl.NE), j] = 1 - t
    B[np.arange(bl.NE), j + 1] += t
    return B


B1 = xsec_basis_1d()
B_ND = np.tile(B1, (bl.LBNF_LIKE.ndet, 1)) * X_PRIOR       # standard-normal parameters -> 30% prior per node
LN_SIG = {"none": np.zeros(bl.NE),
          "tilt+bump": 0.15 * np.tanh((LNE - np.log(2.0)) / 0.6) + 0.10 * np.exp(-0.5 * ((LNE - np.log(0.8)) / 0.3) ** 2)}

# ---------------------------------------------------------------------------- build
t0 = time.time()
lib = fd.make_thin_library()
hyper, _, _ = fd.fit_hyper(lib)
L = fd.prior_sqrt(hyper)
h = target.run_target_stage(N, seed=1)
u = bl.make_copies(h, COPIES, seed=7)
anc = fm.beam_ancestry(h)
ND = fm.BeamFlux("LBNF ND", bl.LBNF_LIKE, h, u, anc, [1, 0, 0], SCALE, GRID)
FD = fm.BeamFlux("LBNF FD", FDG, h, u, anc, [1, 0, 0], SCALE, GRID)
hn = target.run_target_stage(2 * N, seed=101)
un = bl.make_copies(hn, COPIES, seed=107)
wn = hn["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(hn)))
Gn_ND = fm.cache_to_G(bl.transport_cache(hn, bl.Config(*TH_TRUE), un, bl.LBNF_LIKE), hn["n"], ND.nb)
Gn_FD = fm.cache_to_G(bl.transport_cache(hn, bl.Config(*TH_TRUE), un, FDG), hn["n"], FD.nb)
NAT = {"ND": Gn_ND @ wn, "FD": Gn_FD @ wn}
A = {"ND": [ND.G.multiply(ND.weights(z)[None, :]).tocsr(), Gn_ND.multiply(wn[None, :]).tocsr()],
     "FD": [FD.G.multiply(FD.weights(z)[None, :]).tocsr(), Gn_FD.multiply(wn[None, :]).tocsr()]}
M0 = {"ND": ND.value(z, np.zeros(3)), "FD": FD.value(z, np.zeros(3))}
dens = M0["ND"].reshape(7, -1) / np.diff(bl.E_EDGES)
MASK_ND = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
MASK_FD = (EC >= 0.5) & (EC <= 8) & (M0["FD"] > 0)
say(f"built: {h['n']} model exit hadrons, nature {hn['n']} ({time.time() - t0:.0f}s); ND bins {MASK_ND.sum()}, FD bins {MASK_FD.sum()}")


def mc(Lop_list):
    """Exact MC covariance of a linear map of fluxes sharing samples: sum over (model, nature) of (sum_k L_k A_k)(...)^T."""
    out = 0.0
    for s in range(2):
        acc = None
        for key, Lop in Lop_list:
            term = sp.csr_matrix(Lop) @ A[key][s]
            acc = term if acc is None else acc + term
        out = out + (acc @ acc.T).toarray()
    return out


def sel_matrix(mask):
    idx = np.flatnonzero(mask)
    return sp.csr_matrix((np.ones(idx.size), (np.arange(idx.size), idx)), shape=(idx.size, mask.size))


# --------------------------------------------------------------- PRISM residual target
L_KM, DM2 = 1300.0, 2.5e-3
P_OSC = 1.0 - np.sin(1.267 * DM2 * L_KM / EC) ** 2
PSEL = (EC >= 0.5) & (EC <= 4.0)
Aprism = np.stack([M0["ND"].reshape(7, -1)[i][PSEL] for i in range(7)], 1)
bprism = (M0["FD"] * P_OSC)[PSEL]
sc = np.abs(Aprism).max(0)
lam = 1e-3 * np.trace((Aprism / sc).T @ (Aprism / sc)) / 7
c = np.linalg.solve((Aprism / sc).T @ (Aprism / sc) + lam * np.eye(7), (Aprism / sc).T @ bprism) / sc
idx_sel = np.flatnonzero(PSEL)
W_FD = np.zeros((idx_sel.size, bl.NE)); W_FD[np.arange(idx_sel.size), idx_sel] = P_OSC[idx_sel]
W_ND = np.zeros((idx_sel.size, 7 * bl.NE))
for i in range(7):
    W_ND[np.arange(idx_sel.size), i * bl.NE + idx_sel] = -c[i]
res_nom = W_FD @ M0["FD"] + W_ND @ M0["ND"]
say(f"PRISM: coefficients fitted on the nominal model over 0.5-4 GeV; nominal residual rms / peak of "
    f"Phi_FD*P = {np.sqrt(np.mean(res_nom ** 2)) / bprism.max():.3f}")


def targets():
    s15 = (EC >= 1) & (EC <= 5)
    nd15 = np.zeros(ND.nb, bool); nd15[:bl.NE] = s15
    a_, b_ = M0["FD"][s15].sum(), M0["ND"][nd15].sum()
    one_fd = s15.astype(float)[None, :]; one_nd = nd15.astype(float)[None, :]
    var_fd = mc([("FD", one_fd)])
    var_r = mc([("FD", one_fd / b_), ("ND", -one_nd * a_ / b_ ** 2)])
    return [
        gf.Target("FD bins", "bins", FD, MASK_FD, "LBNF", truth=NAT["FD"][MASK_FD], C_mc=mc([("FD", sel_matrix(MASK_FD).toarray())])),
        gf.Target("FD 1-5 GeV", "sum", FD, s15, "LBNF", truth=np.array([NAT["FD"][s15].sum()]), C_mc=var_fd),
        gf.Target("FD/ND 1-5 GeV", "ratio", FD, s15, "LBNF", ND, nd15, "LBNF",
                  truth=np.array([NAT["FD"][s15].sum() / NAT["ND"][nd15].sum()]), C_mc=var_r),
        gf.Target("PRISM residual", "lincomb", FD, None, "LBNF", terms=[(FD, "LBNF", W_FD), (ND, "LBNF", W_ND)],
                  truth=W_FD @ NAT["FD"] + W_ND @ NAT["ND"], C_mc=mc([("FD", W_FD), ("ND", W_ND)])),
    ]


TG = targets()
GROUPS = {"LBNF": 3, "norm:LBNF ND": 1, "norm:nu-e": 1, "xsec": len(X_NODES)}
model = gf.GlobalModel(L, GROUPS)

# nu-e standard candle: on-axis flux in 4 energy bins
NUE_EDGES = [0.5, 1.0, 2.0, 4.0, 10.0]
Rnue = np.zeros((4, ND.nb))
for k in range(4):
    Rnue[k, :bl.NE] = (EC >= NUE_EDGES[k]) & (EC < NUE_EDGES[k + 1])
NUE = fm.Rebinned("nu-e", ND, Rnue)


def datasets(kind, truth_sig, expo, rng=None):
    sig = np.exp(np.tile(LN_SIG[truth_sig], 7))
    rate = (sig * NAT["ND"])[MASK_ND]
    C = np.diag(rate ** 2 / (expo * rate / rate.sum())) + np.diag((0.005 * rate) ** 2)
    y = rate.copy()
    if rng is not None:
        y = rate * np.exp(0.02 * rng.standard_normal()) + np.linalg.cholesky(C) @ rng.standard_normal(rate.size)
    Smask = sel_matrix(MASK_ND).toarray()
    Cmc = mc([("ND", Smask * np.tile(np.exp(LN_SIG[truth_sig]), 7)[MASK_ND][:, None])])
    nd = gf.Dataset("LBNF ND", "flux", ND, y, C, mask=MASK_ND, group="LBNF", C_mc=Cmc, norm=0.02,
                    xsec_group="xsec" if kind in ("X", "XC") else None, xsec_basis=B_ND if kind in ("X", "XC") else None)
    thin = [gf.Dataset(t.name, "thin", t,
                       t.truth if rng is None else t.truth + np.linalg.cholesky(t.C) @ rng.standard_normal(len(t.truth)), t.C)
            for t in lib if t.in_fit]
    out = thin + [nd]
    if kind == "XC":
        yn = Rnue @ NAT["ND"]
        Cn = np.diag((0.04 * yn) ** 2)
        if rng is not None:
            yn = yn * np.exp(0.03 * rng.standard_normal()) + np.linalg.cholesky(Cn) @ rng.standard_normal(4)
        out.append(gf.Dataset("nu-e", "flux", NUE, yn, Cn, mask=np.ones(4, bool), group="LBNF",
                              C_mc=mc([("ND", Rnue)]), norm=0.03))
    return out


def evaluate(res):
    out = {}
    for tg in TG:
        mean, cov = gf.predict(model, res, tg)
        if tg.kind in ("bins", "lincomb"):
            c2, k = gf.chi2_modes(tg.truth - mean, cov)
            out[tg.name] = dict(chi2=c2, modes=k)
            if tg.kind == "lincomb":
                out[tg.name]["max_bias_over_peak"] = float(np.max(np.abs(mean - tg.truth)) / bprism.max())
                out[tg.name]["sd_over_peak"] = float(np.median(np.sqrt(np.diag(cov))) / bprism.max())
        else:
            sd = float(np.sqrt(cov[0, 0]))
            out[tg.name] = dict(pull=float((mean[0] - tg.truth[0]) / sd), rel_sd=sd / float(tg.truth[0]))
    d_, t_ = model.split(res.p)
    a = t_["xsec"] * X_PRIOR
    true = np.interp(X_NODES, LNE, LN_SIG_CUR)
    k2 = np.argmin(np.abs(X_NODES - np.log(2.0)))
    out["xsec shape error at nodes (rel. to 2 GeV)"] = float(np.sqrt(np.mean(((a - a[k2]) - (true - true[k2])) ** 2)))
    out["beam theta (sigma)"] = [float(x) for x in t_["LBNF"]]
    out["field |u| rms"] = float(np.sqrt(np.mean(res.p[:fd.N_FIELD] ** 2)))
    return out


say("\n== Asimov fits: does the flux model absorb a cross-section distortion? ==")
for truth_sig in ("none", "tilt+bump"):
    LN_SIG_CUR = LN_SIG[truth_sig]
    for expo in (1e5, 1e8):
        for kind in ("F", "X", "XC"):
            res = gf.fit(model, datasets(kind, truth_sig, expo), "exact", max_iter=25)
            ev = evaluate(res)
            ev["nd_chi2_per_bin"] = res.chi2["LBNF ND"][0] / res.chi2["LBNF ND"][1]
            R[f"{truth_sig}|{expo:.0e}|{kind}"] = ev
            pr = ev["PRISM residual"]
            say(f"  [sigma {truth_sig:9s} {expo:.0e} {kind:2s}] ND chi2/bin {ev['nd_chi2_per_bin']:6.2f} | "
                f"FD 1-5 pull {ev['FD 1-5 GeV']['pull']:+6.2f} (sd {ev['FD 1-5 GeV']['rel_sd']:.3f}) | "
                f"FD/ND pull {ev['FD/ND 1-5 GeV']['pull']:+6.2f} (sd {ev['FD/ND 1-5 GeV']['rel_sd']:.4f}) | "
                f"FD bins chi2 {ev['FD bins']['chi2']:6.1f}/{ev['FD bins']['modes']} | PRISM residual chi2 {pr['chi2']:6.1f}/{pr['modes']}, "
                f"max bias {pr['max_bias_over_peak']:.3f} of peak (sd {pr['sd_over_peak']:.3f}) | "
                f"theta {np.round(ev['beam theta (sigma)'], 2)} | xsec shape err {ev['xsec shape error at nodes (rel. to 2 GeV)']:.3f}")

say(f"\n== coverage: {N_PE} pseudo-experiments, sigma tilt+bump, 1e8 events ==")
LN_SIG_CUR = LN_SIG["tilt+bump"]
for kind in ("F", "X", "XC"):
    p0 = None
    pulls = {"FD 1-5 GeV": [], "FD/ND 1-5 GeV": []}
    pr = []
    for i in range(N_PE):
        rng = np.random.default_rng(500 + i)
        res = gf.fit(model, datasets(kind, "tilt+bump", 1e8, rng), "exact", p_init=p0, max_iter=25)
        p0 = res.p
        ev = evaluate(res)
        for k in pulls:
            pulls[k].append(ev[k]["pull"])
        pr.append(ev["PRISM residual"]["chi2"] / ev["PRISM residual"]["modes"])
    R[f"PE|{kind}"] = {k: dict(mean=float(np.mean(v)), rms=float(np.sqrt(np.mean(np.square(v)))),
                               cover68=float(np.mean(np.abs(v) < 1))) for k, v in pulls.items()}
    R[f"PE|{kind}"]["PRISM chi2/K mean"] = float(np.mean(pr))
    say(f"  [{kind:2s}] " + " | ".join(f"{k}: mean {v['mean']:+.2f} rms {v['rms']:.2f} in 1 sd {v['cover68']:.2f}"
                                    for k, v in R[f'PE|{kind}'].items() if isinstance(v, dict))
        + f" | PRISM residual chi2/K {np.mean(pr):.2f}")

say(f"\ntotal time {time.time() - t0:.0f}s")
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")
