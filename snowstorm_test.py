"""Nine beam-configuration parameters: SnowStorm (linear / quadratic, over decay copies) vs +-1 sigma.

Stage R  response accuracy against brute-force re-tracking (common random numbers):
         18 single-parameter points at +-2 sigma, 20 joint draws at 1 sigma, 10 joint draws at 2 sigma;
         LBNF-like near detector (7 positions) and far detector.
Stage G  global fit: thin-target data + near-detector flux data (2% normalisation parameter), 9 beam
         parameters shared by near and far detector; nature = independent sample, nature hadron model,
         true configuration drawn from the prior; 1e6 and 1e8 events; targets: far-detector flux,
         far/near ratio, far-detector bins, PRISM residual; beam-parameter recovery.

Usage:  python -I snowstorm_test.py [--fast]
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

from hpmorph import beamconfig as bc  # noqa: E402
from hpmorph import beamline as bl  # noqa: E402
from hpmorph import field as fd  # noqa: E402
from hpmorph import flux_models as fm  # noqa: E402
from hpmorph import globalfit as gf  # noqa: E402
from hpmorph import target  # noqa: E402

FAST = "--fast" in sys.argv
N = 40_000 if FAST else 150_000
COPIES = 2 if FAST else 3
K_SS = 6 if FAST else 16
N_PE = 4 if FAST else 15
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "snowstorm")
os.makedirs(OUT, exist_ok=True)
log, R = [], {"config": dict(N=N, copies=COPIES, K_snowstorm=K_SS)}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
FDG = bl.Geometry(name="LBNF-like FD", z_det=1.3e6, det_x=(0.0,))
GEOS = {"ND": bl.LBNF_LIKE, "FD": FDG}
z = np.zeros(fd.N_FIELD)

t0 = time.time()
lib = fd.make_thin_library()
hyper, _, _ = fd.fit_hyper(lib)
L = fd.prior_sqrt(hyper)
h = target.run_target_stage(N, seed=1)
u = bl.make_copies(h, COPIES, seed=7)
anc = fm.beam_ancestry(h)
G0 = {k: bc.nominal_G(h, u, g) for k, g in GEOS.items()}
PHI0 = {k: G0[k] @ h["w0"] for k in GEOS}
dens = PHI0["ND"].reshape(7, -1) / np.diff(bl.E_EDGES)
MASK = {"ND": ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel(),
        "FD": (EC >= 0.5) & (EC <= 8) & (PHI0["FD"] > 0)}
say(f"model sample: {h['n']} exit hadrons x {COPIES} copies ({time.time() - t0:.0f}s)")

# validation observables: flux per off-axis position (0.3-10 GeV) and on-axis energy bands
BANDS = [(0.3, 1), (1, 2), (2, 3), (3, 5), (5, 10)]
def agg_matrix(ndet):
    rows = []
    if ndet > 1:
        for dd in range(ndet):
            r = np.zeros(ndet * bl.NE); r[dd * bl.NE:(dd + 1) * bl.NE] = (EC >= 0.3) & (EC <= 10); rows.append(r)
    for lo, hi in BANDS:
        r = np.zeros(ndet * bl.NE); r[:bl.NE] = (EC >= lo) & (EC < hi); rows.append(r)
    return np.array(rows)
AGG = {k: agg_matrix(g.ndet) for k, g in GEOS.items()}
AGG_NAMES = {"ND": [f"pos {x:.0f} m" for x in bl.LBNF_LIKE.det_x] + [f"on-axis {lo}-{hi}" for lo, hi in BANDS],
             "FD": [f"{lo}-{hi} GeV" for lo, hi in BANDS]}

# ----------------------------------------------------------------- test points (stage R)
rng = np.random.default_rng(77)
tests = []
for j in range(bc.P):
    for sg in (+2.0, -2.0):
        e = np.zeros(bc.P); e[j] = sg
        tests.append(("single 2 sigma", e))
tests += [("joint 1 sigma", rng.standard_normal(bc.P)) for _ in range(10 if FAST else 20)]
tests += [("joint 2 sigma", 2 * rng.standard_normal(bc.P)) for _ in range(5 if FAST else 10)]
T_EVAL = np.array([t for _, t in tests])

# ----------------------------------------------------------------- responses
RESP, COST, VAR_AT, PM = {k: {} for k in GEOS}, {}, {k: {} for k in GEOS}, {}
for k, g in GEOS.items():
    t1 = time.time()
    pm = bc.pm_sigma(h, u, g, h["w0"], agg=AGG[k])
    PM[k] = pm
    COST["+-1 sigma"] = f"{2 * bc.P} configurations x {COPIES} copies x 2 transports"
    RESP[k]["pm_linear"] = (pm["beta_lin"], pm["var_lin"])
    RESP[k]["pm_separable"] = (pm["beta_sep"], pm["var_sep"])
    VAR_AT[k]["pm_linear"] = np.stack([bc.pm_var_at(pm, t, False, agg=True) for t in T_EVAL])
    VAR_AT[k]["pm_separable"] = np.stack([bc.pm_var_at(pm, t, True, agg=True) for t in T_EVAL])
    t2 = time.time()
    ss = bc.snowstorm(h, g, h["w0"], K=K_SS, t_eval=T_EVAL, agg=AGG[k])
    COST["SnowStorm"] = f"1 ensemble x {K_SS} copies x 2 transports"
    b_lin = ss["beta"].copy(); b_lin[bc.P:] = 0.0
    RESP[k]["ss_linear"] = (b_lin, ss["var_lin"])
    RESP[k]["ss_quadratic"] = (ss["beta"], ss["var_quad"])
    VAR_AT[k]["ss_linear"], VAR_AT[k]["ss_quadratic"] = ss["var_lin_at"], ss["var_quad_at"]
    # energy-smoothed responses (noise-weighted projection on a smooth basis in ln E, per position)
    pm_fine_at = np.stack([bc.pm_var_at(pm, t, False) for t in T_EVAL])
    b_s, v_s, va_s = bc.smooth(pm["beta_lin"], pm["var_lin"], g.ndet, var_at_fine=pm_fine_at)
    RESP[k]["pm_linear_smooth"] = (b_s, v_s); VAR_AT[k]["pm_linear_smooth"] = va_s @ (AGG[k] ** 2).T
    b_s, v_s, va_s = bc.smooth(ss["beta"], ss["var_quad"], g.ndet, var_at_fine=ss["var_quad_at_fine"])
    RESP[k]["ss_quadratic_smooth"] = (b_s, v_s); VAR_AT[k]["ss_quadratic_smooth"] = va_s @ (AGG[k] ** 2).T
    say(f"responses for {k}: +-1 sigma {t2 - t1:.0f}s, SnowStorm {time.time() - t2:.0f}s")
METHODS = ("pm_linear", "pm_separable", "ss_linear", "ss_quadratic", "pm_linear_smooth", "ss_quadratic_smooth")

# ----------------------------------------------------------------- stage R
say("\n== Stage R: response accuracy vs brute-force re-tracking (independent decay draws) ==")
u_test = bl.make_copies(h, COPIES, seed=4242)
R["R"] = {}
for k, g in GEOS.items():
    Ag = AGG[k]
    acc = {(cls, meth): {"chi2": [], "maxpull": []} for cls in ("single 2 sigma", "joint 1 sigma", "joint 2 sigma") for meth in METHODS}
    worst = {meth: (0.0, None) for meth in METHODS}
    for it_, (cls, t) in enumerate(tests):
        d, e = bc.shift(h, t, u_test, g, h["w0"], agg=Ag)
        for meth in METHODS:
            beta, _ = RESP[k][meth]
            pred = Ag @ (bc.features(t)[0] @ beta)
            var = e ** 2 + VAR_AT[k][meth][it_]
            pull = (pred - d) / np.sqrt(var)
            acc[(cls, meth)]["chi2"].append(float(np.mean(pull ** 2)))
            acc[(cls, meth)]["maxpull"].append(float(np.max(np.abs(pull))))
            j = int(np.argmax(np.abs(pull)))
            if abs(pull[j]) > worst[meth][0]:
                worst[meth] = (float(abs(pull[j])), f"{cls}, t = {np.round(t, 1).tolist()}, {AGG_NAMES[k][j]}")
    R["R"][k] = {}
    for cls in ("single 2 sigma", "joint 1 sigma", "joint 2 sigma"):
        row = {meth: dict(chi2_per_obs_mean=float(np.mean(acc[(cls, meth)]["chi2"])),
                          max_pull_median=float(np.median(acc[(cls, meth)]["maxpull"]))) for meth in METHODS}
        R["R"][k][cls] = row
        say(f"  [{k}] {cls:15s} " + " | ".join(
            f"{meth} {row[meth]['chi2_per_obs_mean']:.2f}" for meth in METHODS) + "   (chi2/obs)")
    for meth in METHODS:
        say(f"     worst {meth:12s}: |pull| {worst[meth][0]:6.1f} at {worst[meth][1]}")
    R["R"][k]["worst"] = {m_: worst[m_] for m_ in METHODS}
say("  (observables: flux per off-axis position and on-axis energy bands; pulls use the re-tracking noise plus "
    "each estimator's exact noise at that point, so chi2/obs ~ 1 means the estimator is right within its own noise)")

# ----------------------------------------------------------------- stage G
say("\n== Stage G: global fit with 9 beam parameters ==")
rng = np.random.default_rng(2027)
t_true = rng.standard_normal(bc.P)
say("  true configuration (sigma): " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(bc.NAMES, t_true)))
CLOSURE = {}
for k, g in GEOS.items():
    d_true, _ = bc.shift(h, t_true, u_test, g, h["w0"])
    CLOSURE[k] = PHI0[k] + d_true          # same hadrons, true configuration, base hadron model
hn = target.run_target_stage(2 * N, seed=101)
un = bl.make_copies(hn, COPIES, seed=107)
wn = hn["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(hn)))
NAT, A_NAT = {}, {}
for k, g in GEOS.items():
    C = un.shape[0]
    blocks = []
    for sl, _ in bl._chunks(hn):
        acc = None
        for c in range(C):
            mm_ = bc._contrib(hn, t_true * bc.SIGMA, un[c], g, sl)
            acc = mm_ if acc is None else acc + mm_
        blocks.append(acc / C)
    Gn = sp.vstack(blocks).T.tocsr()
    NAT[k] = Gn @ wn
    A_NAT[k] = Gn.multiply(wn[None, :]).tocsr()
A_MOD = {k: G0[k].multiply(h["w0"][None, :]).tocsr() for k in GEOS}


def mc(terms):
    out = 0.0
    for AA in (A_MOD, A_NAT):
        acc = None
        for k, W in terms:
            tm = sp.csr_matrix(W) @ AA[k]
            acc = tm if acc is None else acc + tm
        out = out + (acc @ acc.T).toarray()
    return out


def sel(mask):
    idx = np.flatnonzero(mask)
    S = np.zeros((idx.size, mask.size)); S[np.arange(idx.size), idx] = 1
    return S


# PRISM residual operator (coefficients from the nominal model)
P_OSC = 1.0 - np.sin(1.267 * 2.5e-3 * 1300.0 / EC) ** 2
PSEL = (EC >= 0.5) & (EC <= 4.0)
Ap = np.stack([PHI0["ND"].reshape(7, -1)[i][PSEL] for i in range(7)], 1)
bp = (PHI0["FD"] * P_OSC)[PSEL]
scl = np.abs(Ap).max(0)
lam = 1e-3 * np.trace((Ap / scl).T @ (Ap / scl)) / 7
cP = np.linalg.solve((Ap / scl).T @ (Ap / scl) + lam * np.eye(7), (Ap / scl).T @ bp) / scl
isel = np.flatnonzero(PSEL)
W_FD = np.zeros((isel.size, bl.NE)); W_FD[np.arange(isel.size), isel] = P_OSC[isel]
W_ND = np.zeros((isel.size, 7 * bl.NE))
for i in range(7):
    W_ND[np.arange(isel.size), i * bl.NE + isel] = -cP[i]

s15 = (EC >= 1) & (EC <= 5)
nd15 = np.zeros(7 * bl.NE, bool); nd15[:bl.NE] = s15
a_, b_ = PHI0["FD"][s15].sum(), PHI0["ND"][nd15].sum()
GROUPS = {"beam": bc.P, "norm:LBNF ND": 1}
model = gf.GlobalModel(L, GROUPS)
R["G"] = {"t_true": t_true.tolist()}


def build(meth):
    objs = {k: bc.ResponseFlux(f"LBNF {k}", g, h, anc, G0[k], *RESP[k][meth]) for k, g in GEOS.items()}
    TG = [
        gf.Target("FD bins", "bins", objs["FD"], MASK["FD"], "beam", truth=NAT["FD"][MASK["FD"]], C_mc=mc([("FD", sel(MASK["FD"]))])),
        gf.Target("FD 1-5 GeV", "sum", objs["FD"], s15, "beam", truth=np.array([NAT["FD"][s15].sum()]),
                  C_mc=mc([("FD", s15[None, :].astype(float))])),
        gf.Target("FD/ND 1-5 GeV", "ratio", objs["FD"], s15, "beam", objs["ND"], nd15, "beam",
                  truth=np.array([NAT["FD"][s15].sum() / NAT["ND"][nd15].sum()]),
                  C_mc=mc([("FD", s15[None, :] / b_), ("ND", -nd15[None, :].astype(float) * a_ / b_ ** 2)])),
        gf.Target("PRISM residual", "lincomb", objs["FD"], None, "beam", terms=[(objs["FD"], "beam", W_FD), (objs["ND"], "beam", W_ND)],
                  truth=W_FD @ NAT["FD"] + W_ND @ NAT["ND"], C_mc=mc([("FD", W_FD), ("ND", W_ND)])),
    ]
    return objs, TG


def datasets(objs, expo, rng_=None, closure=False):
    m = MASK["ND"]
    phi = (CLOSURE if closure else NAT)["ND"][m]
    C = np.diag(phi ** 2 / (expo * phi / phi.sum())) + np.diag((0.005 * phi) ** 2)
    y = phi.copy()
    if rng_ is not None:
        y = phi * np.exp(0.02 * rng_.standard_normal()) + np.linalg.cholesky(C) @ rng_.standard_normal(phi.size)
    if closure:
        return [gf.Dataset(t.name, "thin", t, 0.0 * t.truth, t.C) for t in lib if t.in_fit] + [
            gf.Dataset("LBNF ND", "flux", objs["ND"], y, C, mask=m, group="beam", C_mc=mc_closure, norm=0.02)]
    thin = [gf.Dataset(t.name, "thin", t, t.truth if rng_ is None else
                       t.truth + np.linalg.cholesky(t.C) @ rng_.standard_normal(len(t.truth)), t.C) for t in lib if t.in_fit]
    return thin + [gf.Dataset("LBNF ND", "flux", objs["ND"], y, C, mask=m, group="beam", C_mc=mc([("ND", sel(m))]), norm=0.02)]


Y_IDX = [3, 5, 8]     # vertical offsets: detectors are displaced only in x, so a common flip of all y offsets
                      # leaves every flux unchanged (sign-degenerate); compare after aligning that sign


def starts(p_ref=None):
    """Start points: the reference (or zero) and the vertical offsets displaced to +1.5 and +3 sigma."""
    base = np.zeros(model.npar) if p_ref is None else p_ref.copy()
    a, _ = model.off["beam"]
    out = [base]
    for v in (1.5, 3.0):
        q = base.copy(); q[[a + i for i in Y_IDX]] = v
        out.append(q)
    return out


def beam_recovery(res):
    a, n_ = model.off["beam"]
    Jt = np.zeros((n_, model.npar)); Jt[:, a:a + n_] = np.eye(n_)
    cov = res.post_cov_of(Jt)
    best = None
    for sgn in (1.0, -1.0):
        tf = res.p[a:a + n_].copy(); tf[Y_IDX] *= sgn
        dlt = tf - t_true
        c2 = float(dlt @ np.linalg.solve(cov, dlt))
        if best is None or c2 < best[0]:
            best = (c2, tf, sgn)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return dict(chi2=best[0], dof=n_, y_sign=best[2], t_fit=best[1].tolist(), sd=sd.tolist(),
                pulls=((best[1] - t_true) / sd).tolist())


def evaluate(res, TG):
    out = {}
    for tg in TG:
        mean, cov = gf.predict(model, res, tg)
        if tg.kind in ("bins", "lincomb"):
            c2, kk = gf.chi2_modes(tg.truth - mean, cov)
            out[tg.name] = dict(chi2=c2, modes=kk)
        else:
            sd = float(np.sqrt(cov[0, 0]))
            out[tg.name] = dict(pull=float((mean[0] - tg.truth[0]) / sd), rel_sd=sd / float(tg.truth[0]))
    br = beam_recovery(res)
    out["beam"] = br
    out["theta post sd"] = br["sd"]
    return out


# closure MC covariance: model sample only (the 'truth' re-uses its hadrons with independent decay draws)
mc_closure = (sel(MASK["ND"]) @ A_MOD["ND"] @ (sel(MASK["ND"]) @ A_MOD["ND"]).T)
mc_closure = 2 * np.asarray(mc_closure)
say("  closure (truth = model hadrons re-tracked at the true configuration, base hadron model), 1e8:")
for meth in METHODS:
    objs, TG = build(meth)
    res0 = gf.fit(model, datasets(objs, 1e8, closure=True), "exact", max_iter=25)
    res = gf.fit_multistart(model, datasets(objs, 1e8, closure=True), "exact", starts(), max_iter=25)
    br0 = beam_recovery(res0)
    br = beam_recovery(res)
    R["G"][f"closure_single_start|{meth}"] = dict(beam=br0, objective=res0.objective)
    R["G"][f"closure|{meth}"] = dict(beam=br, nd_chi2_per_bin=res.chi2["LBNF ND"][0] / res.chi2["LBNF ND"][1])
    say(f"    [{meth:12s}] ND chi2/bin {res.chi2['LBNF ND'][0] / res.chi2['LBNF ND'][1]:.2f} | beam chi2 "
        f"{br['chi2']:.1f}/{br['dof']} (single start {br0['chi2']:.1f}; objective {res.objective:.1f} vs {res0.objective:.1f}) | fitted "
        + " ".join(f"{x:+.1f}" for x in br["t_fit"]) + " | pulls " + " ".join(f"{x:+.1f}" for x in br["pulls"]))
say("  with nature (independent sample, nature hadron model):")
for meth in METHODS:
    objs, TG = build(meth)
    for expo in (1e6, 1e8):
        res = gf.fit_multistart(model, datasets(objs, expo), "exact", starts(), max_iter=25)
        ev = evaluate(res, TG)
        ev["nd_chi2_per_bin"] = res.chi2["LBNF ND"][0] / res.chi2["LBNF ND"][1]
        R["G"][f"{meth}|{expo:.0e}"] = ev
        br = ev["beam"]
        say(f"  [{meth:12s} {expo:.0e}] it {res.iters:2d} ND chi2/bin {ev['nd_chi2_per_bin']:5.2f} | FD 1-5 pull {ev['FD 1-5 GeV']['pull']:+5.2f} | "
            f"FD/ND pull {ev['FD/ND 1-5 GeV']['pull']:+5.2f} (sd {ev['FD/ND 1-5 GeV']['rel_sd']:.4f}) | FD bins chi2 "
            f"{ev['FD bins']['chi2']:5.1f}/{ev['FD bins']['modes']} | PRISM chi2 {ev['PRISM residual']['chi2']:5.1f}/{ev['PRISM residual']['modes']} | "
            f"beam chi2 {br['chi2']:.1f}/{br['dof']}")
    if meth == "ss_quadratic_smooth":
        say("  beam-parameter posterior sd at 1e8 (ss_quadratic_smooth): " + ", ".join(
            f"{n} sd {s:.2f}" for n, s in zip(bc.NAMES, R["G"][f"{meth}|1e+08"]["theta post sd"])))

say(f"\n== Stage G coverage: {N_PE} pseudo-experiments at 1e8 ==")
for meth in ("pm_linear", "ss_quadratic", "pm_linear_smooth", "ss_quadratic_smooth"):
    objs, TG = build(meth)
    pulls = {"FD 1-5 GeV": [], "FD/ND 1-5 GeV": []}
    prism, p0 = [], None
    for i in range(N_PE):
        res = gf.fit_multistart(model, datasets(objs, 1e8, np.random.default_rng(900 + i)), "exact",
                                starts() + ([p0] if p0 is not None else []), max_iter=25)
        p0 = res.p
        ev = evaluate(res, TG)
        for kk in pulls:
            pulls[kk].append(ev[kk]["pull"])
        prism.append(ev["PRISM residual"]["chi2"] / ev["PRISM residual"]["modes"])
    R["G"][f"PE|{meth}"] = {kk: dict(mean=float(np.mean(v)), rms=float(np.sqrt(np.mean(np.square(v)))),
                                     cover68=float(np.mean(np.abs(v) < 1))) for kk, v in pulls.items()}
    R["G"][f"PE|{meth}"]["PRISM chi2/K"] = float(np.mean(prism))
    say(f"  [{meth:12s}] " + " | ".join(f"{kk}: mean {v['mean']:+.2f} rms {v['rms']:.2f} in 1 sd {v['cover68']:.2f}"
                                       for kk, v in R["G"][f"PE|{meth}"].items() if isinstance(v, dict))
        + f" | PRISM residual chi2/K {np.mean(prism):.2f}")

R["cost"] = COST
say(f"\ncost: " + "; ".join(f"{k}: {v}" for k, v in COST.items()))
say(f"total time {time.time() - t0:.0f}s")
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")
