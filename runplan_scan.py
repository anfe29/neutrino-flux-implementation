"""Run-plan scan (unoscillated flux): where does a flux-first PRISM analysis break down as the number of
off-axis positions shrinks?

Flux model (the most robust the toy has): shared hadron-production field with exact reweighting; nine
beam-configuration parameters from smoothed quadratic SnowStorm over decay copies; exact MC statistics and
response noise in the likelihood; one detector normalisation parameter; per-position discrepancy terms;
optionally a free sigma(E) block shared by all positions, and a nu-e-like standard candle.

Near detector: 16 candidate positions, 0-30 m in 2 m steps.  A run plan uses N of them (evenly spread,
always including on-axis) with a FLAT POT split.  Exposure is quoted as the number of events the whole POT
would give on-axis.  Data are event rates sigma_true(E) * Phi_nature(E, x) with an energy-dependent
cross-section distortion that is the same at every position.

Fit variants:  F  flux parameters only;  X  + sigma(E) block;  XC  + sigma(E) block + standard candle.
Metrics per (N, exposure, variant):
  far-detector flux 1-5 GeV: pull and sd; far-detector bins chi2;
  sigma(E) shape recovery (relative to 2 GeV) - the flux/cross-section separation;
  beam-parameter chi2 (9 dof, vertical sign aligned);
  in-situ constraint: posterior sd of the far-detector flux relative to a thin-target-only fit;
  PRISM (unoscillated): match of the far-detector flux by a near-detector linear combination fitted on the
  nominal model, the flux-mismatch residual chi2 against truth, and the statistical noise the coefficients
  amplify from the near-detector data.

Usage:  python -I runplan_scan.py [--fast]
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
N_H = 40_000 if FAST else 150_000
COPIES = 2 if FAST else 3
K_SS = 6 if FAST else 16
N_LIST = [1, 2, 4, 8, 16] if FAST else [1, 2, 3, 4, 6, 8, 11, 16]
EXPOS = [1e6, 1e8]
N_PE = 3 if FAST else 10
PE_N = [2, 4, 16]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "runplan")
os.makedirs(OUT, exist_ok=True)
log, R = [], {"config": dict(N_hadrons=N_H, copies=COPIES, K_snowstorm=K_SS, N_list=N_LIST, exposures=EXPOS)}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
LNE = np.log(EC)
NE = bl.NE
ND16 = bl.Geometry(name="LBNF-like ND, 16 positions", det_x=tuple(np.arange(0.0, 31.0, 2.0)))
FDG = bl.Geometry(name="LBNF-like FD", z_det=1.3e6, det_x=(0.0,))
GEOS = {"ND": ND16, "FD": FDG}
NPOS = ND16.ndet
z = np.zeros(fd.N_FIELD)

# ---------------------------------------------------------------- build
t0 = time.time()
lib = fd.make_thin_library()
hyper, _, _ = fd.fit_hyper(lib)
L = fd.prior_sqrt(hyper)
h = target.run_target_stage(N_H, seed=1)
u = bl.make_copies(h, COPIES, seed=7)
anc = fm.beam_ancestry(h)
G0 = {k: bc.nominal_G(h, u, g) for k, g in GEOS.items()}
OBJ = {}
for k, g in GEOS.items():
    ss = bc.snowstorm(h, g, h["w0"], K=K_SS)
    b_s, v_s = bc.smooth(ss["beta"], ss["var_quad"], g.ndet)
    OBJ[k] = bc.ResponseFlux(f"LBNF {k}", g, h, anc, G0[k], b_s, v_s)
PHI0 = {k: G0[k] @ h["w0"] for k in GEOS}
say(f"model: {h['n']} exit hadrons x {COPIES} copies; smoothed quadratic SnowStorm ({K_SS} copies) for "
    f"{NPOS} near-detector positions and the far detector ({time.time() - t0:.0f}s)")

rng = np.random.default_rng(2027)
T_TRUE = rng.standard_normal(bc.P)
hn = target.run_target_stage(2 * N_H, seed=101)
un = bl.make_copies(hn, COPIES, seed=107)
wn = hn["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(hn)))
NAT, A_NAT = {}, {}
for k, g in GEOS.items():
    blocks = []
    for sl, _ in bl._chunks(hn):
        acc = None
        for c in range(COPIES):
            m_ = bc._contrib(hn, T_TRUE * bc.SIGMA, un[c], g, sl)
            acc = m_ if acc is None else acc + m_
        blocks.append(acc / COPIES)
    Gn = sp.vstack(blocks).T.tocsr()
    NAT[k] = Gn @ wn
    A_NAT[k] = Gn.multiply(wn[None, :]).tocsr()
A_MOD = {k: G0[k].multiply(h["w0"][None, :]).tocsr() for k in GEOS}
say("true beam configuration (sigma): " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(bc.NAMES, T_TRUE)))
say(f"nature built ({time.time() - t0:.0f}s)")

# masks
dens = PHI0["ND"].reshape(NPOS, NE) / np.diff(bl.E_EDGES)
MASK_ND_ALL = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True)))   # (pos, E)
MASK_FD = (EC >= 0.5) & (EC <= 8) & (PHI0["FD"] > 0)
S15 = (EC >= 1) & (EC <= 5)
PSEL = (EC >= 0.5) & (EC <= 4.0)

# cross-section truth and block
X_NODES = np.log([0.3, 0.5, 0.8, 1.3, 2.0, 3.0, 5.0, 8.0, 12.0])
X_PRIOR = 0.30
u_ = np.clip(LNE, X_NODES[0], X_NODES[-1])
jj = np.clip(np.searchsorted(X_NODES, u_) - 1, 0, len(X_NODES) - 2)
tt = (u_ - X_NODES[jj]) / (X_NODES[jj + 1] - X_NODES[jj])
B1 = np.zeros((NE, len(X_NODES))); B1[np.arange(NE), jj] = 1 - tt; B1[np.arange(NE), jj + 1] += tt
B_ND = np.tile(B1, (NPOS, 1)) * X_PRIOR
LN_SIG = 0.15 * np.tanh((LNE - np.log(2.0)) / 0.6) + 0.10 * np.exp(-0.5 * ((LNE - np.log(0.8)) / 0.3) ** 2)
SIG_ND = np.exp(np.tile(LN_SIG, NPOS))

GROUPS = {"beam": bc.P, "norm:LBNF ND": 1, "norm:nu-e": 1, "xsec": len(X_NODES)}
model = gf.GlobalModel(L, GROUPS)

# nu-e standard candle: on-axis flux in 4 energy bins
NUE_EDGES = [0.5, 1.0, 2.0, 4.0, 10.0]
Rnue = np.zeros((4, OBJ["ND"].nb))
for kk in range(4):
    Rnue[kk, :NE] = (EC >= NUE_EDGES[kk]) & (EC < NUE_EDGES[kk + 1])
NUE = fm.Rebinned("nu-e", OBJ["ND"], Rnue)


def mc(terms):
    """Exact MC covariance of sum_k W_k Phi_k over model and nature samples (shared hadrons within each)."""
    out = 0.0
    for AA in (A_MOD, A_NAT):
        acc = None
        for key, W in terms:
            tm = sp.csr_matrix(W) @ AA[key]
            acc = tm if acc is None else acc + tm
        out = out + (acc @ acc.T).toarray()
    return out


def sel_rows(mask):
    idx = np.flatnonzero(mask)
    S = np.zeros((idx.size, mask.size)); S[np.arange(idx.size), idx] = 1
    return S


def positions(N):
    return [0] if N == 1 else sorted(set(np.round(np.linspace(0, NPOS - 1, N)).astype(int)))


def nd_mask(pos):
    m = np.zeros((NPOS, NE), bool)
    m[pos] = MASK_ND_ALL[pos]
    return m.ravel()


R0 = (SIG_ND * NAT["ND"]).reshape(NPOS, NE)[0][MASK_ND_ALL[0]].sum()     # on-axis rate per POT (analysis bins)


def datasets(N, expo, variant, rng_=None):
    pos = positions(N)
    m = nd_mask(pos)
    rate = (SIG_ND * NAT["ND"])[m]
    pot = expo / (len(pos) * R0)                    # flat split of a POT that would give `expo` events on-axis
    C = np.diag(rate / pot) + np.diag((0.005 * rate) ** 2)
    y = rate.copy()
    if rng_ is not None:
        y = rate * np.exp(0.02 * rng_.standard_normal()) + np.linalg.cholesky(C) @ rng_.standard_normal(rate.size)
    Cmc = mc([("ND", sel_rows(m) * SIG_ND[m][:, None])])
    xs = variant in ("X", "XC")
    nd = gf.Dataset("LBNF ND", "flux", OBJ["ND"], y, C, mask=m, group="beam", C_mc=Cmc, norm=0.02, disc=0.01,
                    xsec_group="xsec" if xs else None, xsec_basis=B_ND if xs else None)
    thin = [gf.Dataset(t.name, "thin", t, t.truth if rng_ is None else
                       t.truth + np.linalg.cholesky(t.C) @ rng_.standard_normal(len(t.truth)), t.C) for t in lib if t.in_fit]
    out = thin + [nd]
    if variant == "XC":
        yn = Rnue @ NAT["ND"]
        Cn = np.diag((0.04 * yn) ** 2)
        if rng_ is not None:
            yn = yn * np.exp(0.03 * rng_.standard_normal()) + np.linalg.cholesky(Cn) @ rng_.standard_normal(4)
        out.append(gf.Dataset("nu-e", "flux", NUE, yn, Cn, mask=np.ones(4, bool), group="beam",
                              C_mc=mc([("ND", Rnue)]), norm=0.03, disc=0.0))
    return out, pos, pot


def prism(pos):
    """Coefficients matching the UNOSCILLATED far-detector flux with near-detector positions (nominal model)."""
    A = np.stack([PHI0["ND"].reshape(NPOS, NE)[i][PSEL] for i in pos], 1)
    b = PHI0["FD"][PSEL]
    sc = np.abs(A).max(0)
    As = A / sc
    lam = 1e-3 * np.trace(As.T @ As) / len(pos)
    c = np.linalg.solve(As.T @ As + lam * np.eye(len(pos)), As.T @ b) / sc
    idx = np.flatnonzero(PSEL)
    W_FD = np.zeros((idx.size, NE)); W_FD[np.arange(idx.size), idx] = 1.0
    W_ND = np.zeros((idx.size, NPOS * NE))
    for ci, i in zip(c, pos):
        W_ND[np.arange(idx.size), i * NE + idx] = -ci
    match = np.sqrt(np.mean((A @ c - b) ** 2)) / b.max()
    return c, W_FD, W_ND, match


def targets(pos):
    c, W_FD, W_ND, match = prism(pos)
    TG = [
        gf.Target("FD bins", "bins", OBJ["FD"], MASK_FD, "beam", truth=NAT["FD"][MASK_FD],
                  C_mc=mc([("FD", sel_rows(MASK_FD))]), disc=0.01),
        gf.Target("FD 1-5 GeV", "sum", OBJ["FD"], S15, "beam", truth=np.array([NAT["FD"][S15].sum()]),
                  C_mc=mc([("FD", S15[None, :].astype(float))]), disc=0.01),
        gf.Target("PRISM residual", "lincomb", OBJ["FD"], None, "beam",
                  terms=[(OBJ["FD"], "beam", W_FD), (OBJ["ND"], "beam", W_ND)],
                  truth=W_FD @ NAT["FD"] + W_ND @ NAT["ND"], C_mc=mc([("FD", W_FD), ("ND", W_ND)])),
    ]
    return TG, c, W_ND, match


Y_IDX = [3, 5, 8]


def evaluate(res, TG, sd_thin=None):
    out = {}
    for tg in TG:
        mean, cov = gf.predict(model, res, tg)
        if tg.kind in ("bins", "lincomb"):
            c2, k = gf.chi2_modes(tg.truth - mean, cov)
            out[tg.name] = dict(chi2=c2, modes=k)
            if tg.kind == "lincomb":
                pk = PHI0["FD"][PSEL].max()
                out[tg.name].update(max_bias_over_peak=float(np.max(np.abs(mean - tg.truth)) / pk),
                                    sd_over_peak=float(np.median(np.sqrt(np.diag(cov))) / pk))
        else:
            sd = float(np.sqrt(cov[0, 0]))
            out[tg.name] = dict(pull=float((mean[0] - tg.truth[0]) / sd), rel_sd=sd / float(tg.truth[0]))
            if sd_thin is not None:
                out[tg.name]["sd_over_thin_only"] = sd / sd_thin
    d_, t_ = model.split(res.p)
    a = t_["xsec"] * X_PRIOR
    true = np.interp(X_NODES, LNE, LN_SIG)
    k2 = int(np.argmin(np.abs(X_NODES - np.log(2.0))))
    inr = (X_NODES >= np.log(0.5)) & (X_NODES <= np.log(8.0))
    out["xsec shape error"] = float(np.sqrt(np.mean((((a - a[k2]) - (true - true[k2]))[inr]) ** 2)))
    ab, nb_ = model.off["beam"]
    Jt = np.zeros((nb_, model.npar)); Jt[:, ab:ab + nb_] = np.eye(nb_)
    cov = res.post_cov_of(Jt)
    best = min(float((lambda dd: dd @ np.linalg.solve(cov, dd))(
        np.where(np.isin(np.arange(nb_), Y_IDX), sg, 1) * res.p[ab:ab + nb_] - T_TRUE)) for sg in (1, -1))
    out["beam chi2"] = best
    return out


# thin-target-only reference for the far-detector flux constraint
TG16, _, _, _ = targets(positions(16))
res_thin = gf.fit(model, [gf.Dataset(t.name, "thin", t, t.truth, t.C) for t in lib if t.in_fit], "robust")
_, cov_thin = gf.predict(model, res_thin, TG16[1])
SD_THIN = float(np.sqrt(cov_thin[0, 0]))
say(f"thin-target data only: far-detector 1-5 GeV flux sd {SD_THIN / TG16[1].truth[0]:.3f} (relative)")

# ---------------------------------------------------------------- scan
say("\n== Asimov scan: positions x exposure x fit variant (flat run plan, robust treatment) ==")
R["scan"] = {}
P_INIT = {}
for expo in EXPOS:
    for N in N_LIST:
        TG, c, W_ND, match = targets(positions(N))
        for variant in ("F", "X", "XC"):
            ds, pos, pot = datasets(N, expo, variant)
            t1 = time.time()
            res = gf.fit(model, ds, "robust", p_init=P_INIT.get((expo, variant)), max_iter=25)
            P_INIT[(expo, variant)] = res.p
            ev = evaluate(res, TG, SD_THIN)
            # statistical noise the PRISM coefficients amplify from the near-detector data (per FD bin, relative)
            m = nd_mask(pos)
            var_full = np.zeros(NPOS * NE); var_full[m] = (SIG_ND * NAT["ND"])[m] / pot
            amp = np.sqrt((W_ND ** 2) @ var_full) / PHI0["FD"][PSEL]
            ev.update(nd_chi2_per_bin=res.chi2["LBNF ND"][0] / res.chi2["LBNF ND"][1], positions=[float(ND16.det_x[i]) for i in pos],
                      prism_match_rms_over_peak=float(match), prism_coeff_norm=float(np.linalg.norm(c * PHI0["ND"].reshape(NPOS, NE)[pos][:, PSEL].max(1)) / PHI0["FD"][PSEL].max()),
                      prism_stat_noise_median=float(np.median(amp)), iters=res.iters)
            R["scan"][f"{expo:.0e}|{N}|{variant}"] = ev
            say(f"  [{expo:.0e} N={N:2d} {variant:2s}] ({time.time() - t1:4.1f}s) ND chi2/bin {ev['nd_chi2_per_bin']:6.2f} | "
                f"FD 1-5 pull {ev['FD 1-5 GeV']['pull']:+6.2f} sd {ev['FD 1-5 GeV']['rel_sd']:.3f} "
                f"({ev['FD 1-5 GeV']['sd_over_thin_only']:.2f} of thin-only) | FD bins chi2 {ev['FD bins']['chi2']:6.1f}/{ev['FD bins']['modes']} | "
                f"xsec shape err {ev['xsec shape error']:.3f} | beam chi2 {ev['beam chi2']:6.1f}/9 | "
                f"PRISM: match {match:.3f}, residual chi2 {ev['PRISM residual']['chi2']:6.1f}/{ev['PRISM residual']['modes']}, "
                f"stat noise {ev['prism_stat_noise_median']:.4f}")

# ---------------------------------------------------------------- coverage
say(f"\n== coverage: {N_PE} pseudo-experiments, variant X, 1e8 ==")
R["PE"] = {}
for N in PE_N:
    if N not in N_LIST:
        continue
    TG, _, _, _ = targets(positions(N))
    pulls, prs, p0 = [], [], P_INIT.get((1e8, "X"))
    for i in range(N_PE):
        ds, _, _ = datasets(N, 1e8, "X", np.random.default_rng(700 + i))
        res = gf.fit(model, ds, "robust", p_init=p0, max_iter=25)
        ev = evaluate(res, TG)
        pulls.append(ev["FD 1-5 GeV"]["pull"])
        prs.append(ev["PRISM residual"]["chi2"] / ev["PRISM residual"]["modes"])
    R["PE"][str(N)] = dict(mean=float(np.mean(pulls)), rms=float(np.sqrt(np.mean(np.square(pulls)))),
                           cover68=float(np.mean(np.abs(pulls) < 1)), prism_chi2_per_mode=float(np.mean(prs)))
    say(f"  N={N:2d}: FD 1-5 pull mean {np.mean(pulls):+.2f} rms {R['PE'][str(N)]['rms']:.2f}, within 1 sd "
        f"{R['PE'][str(N)]['cover68']:.2f} | PRISM residual chi2/K {np.mean(prs):.2f}")

say(f"\ntotal time {time.time() - t0:.0f}s")
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")
