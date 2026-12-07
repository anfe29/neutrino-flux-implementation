"""Hadron-production misspecification (unoscillated flux): when the hadron-production input is wrong, does
anything in the fit notice before the far-detector flux is biased?

Same flux model and near detector as runplan_scan.py (shared field, smoothed quadratic SnowStorm beam
parameters, exact MC statistics, per-position discrepancy, sigma(E) block, optional nu-e candle; 16 candidate
positions, flat POT over N of them).

Misspecification cases (size k):
  A  normalisation of NA61-like p+C 120 GeV (pi) off by k x its quoted normalisation error      (data wrong)
  B  local bump at high x_F / low pT in the same dataset, k x the quoted per-bin error           (data wrong)
  D  x_F tilt of NA49-like p+C 158 GeV, k x its quoted tilt error (inconsistent with NA61 120)    (data wrong)
  E  nature has extra scaling violation ~ (ln E/120 GeV)^2 that the prior does not expect        (nature outside prior)
  F  nature differs only in UNMEASURED phase space: p->pi at pT > 0.9 GeV and pi->pi tertiary
     production below 30 GeV (the only pi+C data are at 60 GeV)                                  (nature outside prior)
     [a first version used forward production, x_F > 0.5: it does not feed the 1-15 GeV flux at all]
  C  quoted thin-target errors too small by a factor s, or correlations dropped  (pseudo-experiments)

Damage:  far-detector 1-5 GeV pull, far-detector bins chi2, PRISM-residual chi2 (truth = nature).
Detection (Asimov value = non-centrality, quoted as median significance z):
  LOO     leave-one-out predictive chi2 of every thin-target dataset (linearised, one fit; checked against refits)
  PG      tension between the thin-target-only posterior and the near-detector (+candle) data, in the
          directions both constrain
  ND gof, candle gof   goodness of fit of the joint fit
  global  min p-value x number of tests (Bonferroni) -> z
Silent bias: |FD pull| > 1 while global z < 2.

Usage:  python -I hpmisspec.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy import stats  # noqa: E402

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
N_LIST = [1, 4, 16] if FAST else [1, 2, 4, 8, 16]
EXPOS = [1e8] if FAST else [1e6, 1e8]
SIZES = [0, 3] if FAST else [0, 1, 2, 3, 5]
CASES = ["A", "B", "D", "E", "F"]
CONFIGS = ["X", "XC", "XC+hyper"]
N_PE = 3 if FAST else 12
U = 0.025
A_SET = "NA61-like p+C 120 GeV (pi)"
D_SET = "NA49-like p+C 158 GeV (pi)"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "misspec" + ("_fast" if FAST else ""))
os.makedirs(OUT, exist_ok=True)
log, R = [], {"config": dict(N_hadrons=N_H, N_list=N_LIST, exposures=EXPOS, sizes=SIZES, unit=U)}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def dump():
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")


EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
LNE = np.log(EC)
NE = bl.NE
ND16 = bl.Geometry(name="LBNF-like ND, 16 positions", det_x=tuple(np.arange(0.0, 31.0, 2.0)))
FDG = bl.Geometry(name="LBNF-like FD", z_det=1.3e6, det_x=(0.0,))
GEOS = {"ND": ND16, "FD": FDG}
NPOS = ND16.ndet

# ---------------------------------------------------------------- build (model side: never changes)
t0 = time.time()
LIB_CLEAN = fd.make_thin_library()
HYPER0, _, _ = fd.fit_hyper(LIB_CLEAN, hessian=False)
L0 = fd.prior_sqrt(HYPER0)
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
A_MOD = {k: G0[k].multiply(h["w0"][None, :]).tocsr() for k in GEOS}
say(f"model built ({time.time() - t0:.0f}s)")

# nature side: transport matrices are fixed, the weights change with the nature hypothesis
rng = np.random.default_rng(2027)
T_TRUE = rng.standard_normal(bc.P)
hn = target.run_target_stage(2 * N_H, seed=101)
un = bl.make_copies(hn, COPIES, seed=107)
ANC_N = fm.beam_ancestry(hn)
GN = {}
for k, g in GEOS.items():
    blocks = []
    for sl, _ in bl._chunks(hn):
        acc = None
        for c in range(COPIES):
            m_ = bc._contrib(hn, T_TRUE * bc.SIGMA, un[c], g, sl)
            acc = m_ if acc is None else acc + m_
        blocks.append(acc / COPIES)
    GN[k] = sp.vstack(blocks).T.tocsr()
NAT, A_NAT = {}, {}


def set_nature(extras):
    """Install a nature hypothesis: rebuild nature weights, nature flux and the thin-target library."""
    fd.NATURE_EXTRA[:] = extras
    wn = hn["w0"] * np.exp(fd.nature_lnW(ANC_N))
    for k in GEOS:
        NAT[k] = GN[k] @ wn
        A_NAT[k] = GN[k].multiply(wn[None, :]).tocsr()
    return fd.make_thin_library()           # same seed: same noise draws, truth follows nature


set_nature([])
say(f"nature built ({time.time() - t0:.0f}s)")

dens = PHI0["ND"].reshape(NPOS, NE) / np.diff(bl.E_EDGES)
MASK_ND_ALL = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True)))
MASK_FD = (EC >= 0.5) & (EC <= 8) & (PHI0["FD"] > 0)
S15 = (EC >= 1) & (EC <= 5)
S515 = (EC > 5) & (EC <= 15) & (PHI0["FD"] > 0)
PSEL = (EC >= 0.5) & (EC <= 4.0)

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

NUE_EDGES = [0.5, 1.0, 2.0, 4.0, 10.0]
Rnue = np.zeros((4, OBJ["ND"].nb))
for kk in range(4):
    Rnue[kk, :NE] = (EC >= NUE_EDGES[kk]) & (EC < NUE_EDGES[kk + 1])
NUE = fm.Rebinned("nu-e", OBJ["ND"], Rnue)


def mc(terms):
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


R0 = None


def nd_datasets(N, expo, variant, rng_=None, cand=(0.03, 0.04)):
    """Near-detector (+ candle) datasets built from the CURRENT nature."""
    pos = positions(N)
    m = nd_mask(pos)
    rate = (SIG_ND * NAT["ND"])[m]
    r0 = (SIG_ND * NAT["ND"]).reshape(NPOS, NE)[0][MASK_ND_ALL[0]].sum()
    pot = expo / (len(pos) * r0)
    C = np.diag(rate / pot) + np.diag((0.005 * rate) ** 2)
    y = rate.copy()
    if rng_ is not None:
        y = rate * np.exp(0.02 * rng_.standard_normal()) + np.linalg.cholesky(C) @ rng_.standard_normal(rate.size)
    nd = gf.Dataset("LBNF ND", "flux", OBJ["ND"], y, C, mask=m, group="beam",
                    C_mc=mc([("ND", sel_rows(m) * SIG_ND[m][:, None])]), norm=0.02, disc=0.01,
                    xsec_group="xsec", xsec_basis=B_ND)
    out = [nd]
    if variant.startswith("XC"):
        yn = Rnue @ NAT["ND"]
        Cn = np.diag((cand[1] * yn) ** 2)
        if rng_ is not None:
            yn = yn * np.exp(cand[0] * rng_.standard_normal()) + np.linalg.cholesky(Cn) @ rng_.standard_normal(4)
        out.append(gf.Dataset("nu-e", "flux", NUE, yn, Cn, mask=np.ones(4, bool), group="beam",
                              C_mc=mc([("ND", Rnue)]), norm=cand[0], disc=0.0))
    return out, pos, pot


def thin_datasets(lib, rng_=None, quoted=None):
    """Thin-target datasets.  Asimov: the (possibly corrupted) noiseless measurement.  With rng_: the true
    covariance generates the noise; `quoted` (name -> C) is what the analysis is told."""
    out = []
    for t in lib:
        if not t.in_fit:
            continue
        y = getattr(t, "y_asimov", t.truth)
        Ct = getattr(t, "C_true", t.C)
        if rng_ is not None:
            y = y + np.linalg.cholesky(Ct) @ rng_.standard_normal(len(y))
        out.append(gf.Dataset(t.name, "thin", t, y, t.C if quoted is None else quoted[t.name]))
    return out


def prism(pos):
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
    return W_FD, W_ND


def targets(pos):
    """Targets with truth from the CURRENT nature."""
    W_FD, W_ND = prism(pos)
    return [
        gf.Target("FD bins", "bins", OBJ["FD"], MASK_FD, "beam", truth=NAT["FD"][MASK_FD],
                  C_mc=mc([("FD", sel_rows(MASK_FD))]), disc=0.01),
        gf.Target("FD 1-5 GeV", "sum", OBJ["FD"], S15, "beam", truth=np.array([NAT["FD"][S15].sum()]),
                  C_mc=mc([("FD", S15[None, :].astype(float))]), disc=0.01),
        gf.Target("FD 5-15 GeV", "sum", OBJ["FD"], S515, "beam", truth=np.array([NAT["FD"][S515].sum()]),
                  C_mc=mc([("FD", S515[None, :].astype(float))]), disc=0.01),
        gf.Target("PRISM residual", "lincomb", OBJ["FD"], None, "beam",
                  terms=[(OBJ["FD"], "beam", W_FD), (OBJ["ND"], "beam", W_ND)],
                  truth=W_FD @ NAT["FD"] + W_ND @ NAT["ND"], C_mc=mc([("FD", W_FD), ("ND", W_ND)])),
    ]


def damage(model, res, TG):
    out = {}
    for tg in TG:
        mean, cov = gf.predict(model, res, tg)
        if tg.kind == "sum":
            sd = float(np.sqrt(cov[0, 0]))
            key = "FD" if tg.name == "FD 1-5 GeV" else "FD tail"
            out[f"{key} pull"] = float((mean[0] - tg.truth[0]) / sd)
            out[f"{key} rel bias"] = float(mean[0] / tg.truth[0] - 1)
            out[f"{key} rel sd"] = sd / float(tg.truth[0])
        else:
            c2, k = gf.chi2_modes(tg.truth - mean, cov)
            out[tg.name] = (c2, k)
    return out


def zp(z):
    return float(stats.norm.sf(z))


def diagnostics(model, res, res_thin, ds_thin, ds_nd):
    """Raw diagnostic values: {name: (chi2, dof)}.  LOO and PG are projected on the shared directions."""
    raw = {}
    loo = gf.loo_linear(model, res, ds_thin + ds_nd)
    for ds in ds_thin:
        c2, k, full, n = loo[ds.name]
        raw[f"LOO {ds.name}"] = (c2, k, full, n)
    c2, k, full, n = gf.predictive_tension(model, res_thin, ds_nd)
    raw["PG"] = (c2, k, full, n)
    for ds in ds_nd:
        c2, n = res.chi2[ds.name]
        raw[f"gof {ds.name}"] = (c2, n, c2, n)
    return raw


def zscores(raw, null=None, mode="asimov"):
    """Asimov: chi2 - chi2(null, same configuration) is the non-centrality the misspecification adds
    (the null value carries the nature-sample MC noise, which in an Asimov set plays the part of a
    fluctuation, plus the model's own baseline inadequacy) -> median z.  Pseudo-data: observed z."""
    out = {}
    for name, (c2, k, full, n) in raw.items():
        if k == 0:
            out[name] = 0.0
            continue
        if mode == "asimov":
            d = c2 - (null[name][0] if null is not None and name in null else 0.0)
            out[name] = gf.median_z(max(d, 0.0), k)
        else:
            out[name] = float(stats.norm.isf(max(stats.chi2.sf(c2, k), 1e-300)))
    pmin = min(zp(z) for z in out.values())
    out["global"] = max(0.0, float(stats.norm.isf(min(0.5, pmin * len(raw)))))
    loo = {kk[4:]: v for kk, v in out.items() if kk.startswith("LOO ")}
    out["blamed"] = max(loo, key=loo.get)
    out["max LOO"] = max(loo.values())
    return out


# ---------------------------------------------------------------- misspecification catalogue
def bump(t):
    g = np.exp(-0.5 * ((t.xc - 0.40) / 0.08) ** 2) * np.exp(-0.5 * (t.ptc / 0.35) ** 2)
    return g / g.max()


def scenario(case, k):
    """-> (nature extras, {dataset name: dy})"""
    if k == 0:
        return [], {}
    if case == "A":
        return [], {A_SET: lambda t: np.full(len(t.y), k * t.norm)}
    if case == "B":
        return [], {A_SET: lambda t: k * np.sqrt(np.diag(t.C)) * bump(t)}
    if case == "D":
        return [], {D_SET: lambda t: k * t.tilt * (t.xc - 0.25) / 0.25}
    if case == "E":
        def extra(ch, x, pt, E, A):
            v = k * U * (np.log(np.asarray(E) / 120.0) / np.log(10.0)) ** 2 * (1 - 2 * np.asarray(x))
            return v if ch in (0, 2) else 0.0 * v
        return [extra], {}
    if case == "F":
        def extra(ch, x, pt, E, A):
            pt = np.asarray(pt, float) + 0 * np.asarray(x, float)
            if ch == 0:
                return k * U * 2.0 / (1 + np.exp(-(pt - 1.0) / 0.08))
            if ch == 2:
                return k * U * 2.0 / (1 + np.exp(-np.log(30.0 / np.asarray(E, float)) / 0.3)) + 0 * pt
            return 0 * pt
        return [extra], {}
    raise ValueError(case)


def build_lib(case, k):
    extras, shifts = scenario(case, k)
    lib = set_nature(extras)
    out = []
    for t in lib:
        out.append(t.corrupted(shifts[t.name](t)) if t.name in shifts else t.corrupted())
    return out


MODELS = {}


def model_for(lib, refit):
    if not refit:
        return gf.GlobalModel(L0, GROUPS), HYPER0
    hy, _, _ = fd.fit_hyper(lib, hessian=False)
    return gf.GlobalModel(fd.prior_sqrt(hy), GROUPS), hy


def main():
    # ---------------------------------------------------------------- validation of the one-fit LOO
    say("\n== check: linearised leave-one-out vs explicit refits (case A, k=3, N=4, 1e8, XC) ==")
    lib = build_lib("A", 3)
    model = gf.GlobalModel(L0, GROUPS)
    ds_t = thin_datasets(lib); ds_n, _, _ = nd_datasets(4, 1e8, "XC")
    allds = ds_t + ds_n
    res = gf.fit(model, allds, "robust", max_iter=25)
    lin = gf.loo_linear(model, res, allds)
    R["loo_check"] = {}
    for i in [3, 0, 5]:
        ds = allds[i]
        rest = [d for j, d in enumerate(allds) if j != i]
        r2 = gf.fit(model, rest, "robust", p_init=res.p, max_iter=25)
        f, J = model.eval(gf._items([ds]), r2.p)
        cov = r2.post_cov_of(J) + gf.full_cov(model, [ds])
        ex = float((ds.y - f) @ np.linalg.solve(cov, ds.y - f))
        R["loo_check"][ds.name] = (lin[ds.name][2], ex, lin[ds.name][0], lin[ds.name][1])
        say(f"  {ds.name:30s} full chi2: linearised {lin[ds.name][2]:8.2f}  refit {ex:8.2f}  (n={ds.n}); "
            f"projected {lin[ds.name][0]:.2f} on k={lin[ds.name][1]} shared modes")

    say("\n== check: null calibration of PG and LOO with pseudo-data (no corruption, N=4, 1e8, XC) ==")
    lib = build_lib("A", 0)
    ds_n0, _, _ = nd_datasets(4, 1e8, "XC")
    res_t0 = gf.fit(model, thin_datasets(lib), "robust")
    pg_as, kpg, _, _ = gf.predictive_tension(model, res_t0, ds_n0)
    rj0 = gf.fit(model, thin_datasets(lib) + ds_n0, "robust", max_iter=25)
    loo_as, kloo, _, _ = gf.loo_linear(model, rj0, thin_datasets(lib) + ds_n0)[A_SET]
    pgs, loos = [], []
    for i in range(N_PE):
        r_ = np.random.default_rng(900 + i)
        dt = thin_datasets(lib, r_); dn, _, _ = nd_datasets(4, 1e8, "XC", r_)
        rt = gf.fit(model, dt, "robust")
        pgs.append(gf.predictive_tension(model, rt, dn)[0])
        rj = gf.fit(model, dt + dn, "robust", max_iter=25)
        loos.append(gf.loo_linear(model, rj, dt + dn)[A_SET][0])
    R["null_calibration"] = dict(PG_asimov=pg_as, PG_k=kpg, PG_mean=float(np.mean(pgs)), PG_sd=float(np.std(pgs)),
                                 LOO_asimov=loo_as, LOO_k=kloo, LOO_mean=float(np.mean(loos)), LOO_sd=float(np.std(loos)))
    say(f"  PG (projected): k={kpg}, Asimov {pg_as:.2f}; pseudo-data mean {np.mean(pgs):.2f} sd {np.std(pgs):.2f} "
        f"(chi2_k: {kpg} +- {np.sqrt(2 * kpg):.1f}, plus the Asimov value if it were pure non-centrality)")
    say(f"  LOO {A_SET} (projected): k={kloo}, Asimov {loo_as:.2f}; pseudo-data mean {np.mean(loos):.2f} sd {np.std(loos):.2f}")
    dump()

    # ---------------------------------------------------------------- Asimov scan
    say("\n== Asimov scan: case x size x positions x exposure x configuration ==")
    R["scan"] = {}
    R["thin_only"] = {}
    TGS = {N: None for N in N_LIST}
    scen = [("A", 0)] + [(c, k) for c in CASES for k in SIZES if k > 0]
    P_INIT = {}
    NULL, NULL_DMG = {}, {}
    for case, k in scen:
        lib = build_lib(case, k)
        TGS = {N: targets(positions(N)) for N in N_LIST}         # truth follows nature
        for cfg in CONFIGS:
            refit = cfg.endswith("+hyper")
            model, hy = model_for(lib, refit)
            ds_t = thin_datasets(lib)
            res_thin = gf.fit(model, ds_t, "robust")
            dmg_thin = damage(model, res_thin, TGS[N_LIST[-1]][:3])
            key0 = f"{case}|{k}|{cfg}"
            R["thin_only"][key0] = dict(FD_pull=dmg_thin["FD pull"], FD_rel_bias=dmg_thin["FD rel bias"],
                                        FD_rel_sd=dmg_thin["FD rel sd"], tail_pull=dmg_thin["FD tail pull"], hyper=[float(v) for v in hy.vec()])
            for expo in EXPOS:
                for N in N_LIST:
                    t1 = time.time()
                    ds_n, pos, _ = nd_datasets(N, expo, cfg)
                    res = gf.fit(model, ds_t + ds_n, "robust", p_init=P_INIT.get((expo, N, cfg)), max_iter=25)
                    if k == 0:
                        P_INIT[(expo, N, cfg)] = res.p
                    dm = damage(model, res, TGS[N])
                    raw = diagnostics(model, res, res_thin, ds_t, ds_n)
                    nk = f"{cfg}|{expo:.0e}|{N}"
                    if k == 0:
                        NULL[nk] = raw
                        NULL_DMG[nk] = dm
                    z = zscores(raw, NULL.get(nk))
                    ev = dict(dm, raw=raw, z=z,
                              FD_pull_excess=dm["FD pull"] - NULL_DMG[nk]["FD pull"],
                              FD_bias_excess=dm["FD rel bias"] - NULL_DMG[nk]["FD rel bias"],
                              tail_pull_excess=dm["FD tail pull"] - NULL_DMG[nk]["FD tail pull"])
                    R["scan"][f"{key0}|{expo:.0e}|{N}"] = ev
                    gofs = " ".join(f"{kk[4:]} {v:.1f}" for kk, v in z.items() if kk.startswith("gof"))
                    say(f"  [{case} k={k} {cfg:8s} {expo:.0e} N={N:2d}] ({time.time() - t1:4.1f}s) FD pull {dm['FD pull']:+6.2f} "
                        f"(excess {ev['FD_pull_excess']:+5.2f}) bias {dm['FD rel bias']:+.3f} | tail pull excess {ev['tail_pull_excess']:+5.2f} | FD bins {dm['FD bins'][0]:6.1f}/{dm['FD bins'][1]} | "
                        f"PRISM {dm['PRISM residual'][0]:6.1f}/{dm['PRISM residual'][1]} || z: LOO max {z['max LOO']:.1f} "
                        f"({z['blamed'][:16]}) PG {z['PG']:.1f} [k={raw['PG'][1]}] gof {gofs} -> global {z['global']:.1f}")
            say(f"  [{case} k={k} {cfg}] thin-only FD pull {dmg_thin['FD pull']:+.2f} bias {dmg_thin['FD rel bias']:+.3f} "
                f"tail pull {dmg_thin['FD tail pull']:+.2f} "
                f"sd {dmg_thin['FD rel sd']:.3f}; hyper sigma {hy.sigma:.3f} lE {hy.lE:.2f} nugget {hy.nugget:.4f}")
            dump()

    # ---------------------------------------------------------------- case C: quoted errors wrong (pseudo-data)
    say(f"\n== case C: quoted thin-target covariance wrong ({N_PE} pseudo-experiments, 1e8, XC) ==")
    R["C"] = {}
    lib = build_lib("A", 0)
    model = gf.GlobalModel(L0, GROUPS)
    for label in ["s=1", "s=1.5", "s=2", "s=3", "diag"]:
        quoted = {}
        for t in lib:
            if label == "diag":
                quoted[t.name] = np.diag(np.diag(t.C))
            else:
                s = float(label[2:])
                quoted[t.name] = t.C / s ** 2
        for N in ([1, 4, 16] if not FAST else [4]):
            TG = targets(positions(N))
            pulls, gz, chi_thin = [], [], []
            for i in range(N_PE):
                r_ = np.random.default_rng(1300 + i)
                dt = thin_datasets(lib, r_, quoted); dn, _, _ = nd_datasets(N, 1e8, "XC", r_)
                rt = gf.fit(model, dt, "robust")
                rj = gf.fit(model, dt + dn, "robust", p_init=P_INIT.get((1e8, N, "XC")), max_iter=25)
                pulls.append(damage(model, rj, TG)["FD pull"])
                zz = zscores(diagnostics(model, rj, rt, dt, dn), mode="observed")
                gz.append(zz["global"])
                chi_thin.append(sum(rj.chi2[d.name][0] for d in dt) / sum(d.n for d in dt))
            pulls = np.array(pulls)
            R["C"][f"{label}|{N}"] = dict(pull_mean=float(pulls.mean()), pull_rms=float(np.sqrt(np.mean(pulls ** 2))),
                                          cover68=float(np.mean(np.abs(pulls) < 1)), global_z_mean=float(np.mean(gz)),
                                          frac_detected_3sigma=float(np.mean(np.array(gz) >= 3)),
                                          thin_chi2_per_bin=float(np.mean(chi_thin)))
            e = R["C"][f"{label}|{N}"]
            say(f"  [{label:5s} N={N:2d}] FD pull mean {e['pull_mean']:+.2f} rms {e['pull_rms']:.2f} within 1 sd {e['cover68']:.2f} | "
                f"thin chi2/bin {e['thin_chi2_per_bin']:.2f} | global z mean {e['global_z_mean']:.1f}, detected(3sigma) {e['frac_detected_3sigma']:.2f}")
        dump()

    set_nature([])
    say(f"\ntotal time {time.time() - t0:.0f}s")
    dump()


if __name__ == "__main__":
    main()
