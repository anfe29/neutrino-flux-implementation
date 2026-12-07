"""Shared-field framework: build, then test every stage for bias and nonlinearity, up to
high-statistics exposures.

Fluxes   LBNF-like near detector (7 off-axis positions), LBNF-like far detector (1300 km, on-axis),
         NuMI-like near detector (on-axis + 14.6 mrad), toy atmospheric (nu_mu, nu_e x 2 zenith angles).
Shared   one hadron-production field (3 channels x 10 x x 6 pT x 7 ln E nodes x 2 nuclei) + absorption.
Nature   independent MC samples, a hadron model that breaks Feynman scaling and A-independence
         (not representable by the cell field), true beam offsets, true primary-spectrum offsets.

Stages
  S1 prior        hyperparameters fitted to 7 pseudo thin-target sets; transfer to 2 held-out sets
  S2 linearity    exact re-weighting vs footprint (Jacobian) for field draws at 1, 2, 3 sigma;
                  beam-configuration response vs gradient at 1-3 sigma
  S3 overlap      prior correlations between beam and atmospheric observables
  S4 exposure     Asimov fits, 1e4 - 1e8 events per flux dataset, treatments linear / exact / robust,
                  scenarios "beam" and "beam + atmospheric": bias (pull) and precision of
                  far-detector flux, far/near ratio, atmospheric nu_mu and nu_mu/nu_e
  S5 coverage     pseudo-experiments at two exposures
  S6 tension      a NuMI-like flux distortion that no shared parameter can describe
  S7 sensitivity  prior hyperparameters and discrepancy amplitude at the highest exposure

Usage:  python -I hpstress.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

np.seterr(all="ignore")

from hpmorph import atmos  # noqa: E402
from hpmorph import beamline as bl  # noqa: E402
from hpmorph import field as fd  # noqa: E402
from hpmorph import flux_models as fm  # noqa: E402
from hpmorph import globalfit as gf  # noqa: E402
from hpmorph import target  # noqa: E402

FAST = "--fast" in sys.argv
CFG = dict(
    n_lbnf=40_000 if FAST else 150_000, n_numi=30_000 if FAST else 100_000,
    n_atm=30_000 if FAST else 120_000, nature_factor=2, copies=2 if FAST else 3,
    n_pe=4 if FAST else 25,
    exposures=[1e4, 1e6, 1e8] if FAST else [1e4, 1e5, 1e6, 1e7, 1e8],
)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "global")
os.makedirs(OUT, exist_ok=True)
log, R = [], {"config": CFG}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
LBNF_FD = bl.Geometry(name="LBNF-like FD", z_det=1.3e6, det_x=(0.0,))
GRID_LBNF = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
GRID_NUMI = GRID_LBNF
SCALE = np.array([np.hypot(0.005, 0.003), np.hypot(0.0010, 0.0003), np.hypot(0.005, 0.001)])
THETA_TRUE = {"LBNF": np.array([0.997, -0.0006, 0.003]), "NuMI": np.array([1.004, 0.0008, -0.004])}
ATM_TRUE = np.array([0.5, -0.4])          # primary normalisation and spectral index, in prior sigma


def analysis_mask(phi, ndet, lo=0.3, hi=10.0, frac=0.01):
    dens = phi.reshape(ndet, bl.NE) / np.diff(bl.E_EDGES)
    m = ((EC >= lo) & (EC <= hi))[None, :] & (dens > frac * dens.max(1, keepdims=True))
    return m.ravel()


# ===================================================================== build
t0 = time.time()
say("== build ==")
lib = fd.make_thin_library()
hyper, hres, hcov = fd.fit_hyper(lib)
L = fd.prior_sqrt(hyper)
say(f"field: {fd.N_PROD} production + {fd.N_ABS} absorption parameters; hyperparameters fitted "
    f"({time.time() - t0:.0f}s)")

# model samples
h1 = target.run_target_stage(CFG["n_lbnf"], seed=1, length=0.95)
u1 = bl.make_copies(h1, CFG["copies"], seed=7)
anc1 = fm.beam_ancestry(h1)
ND = fm.BeamFlux("LBNF ND", bl.LBNF_LIKE, h1, u1, anc1, [1, 0, 0], SCALE, GRID_LBNF)
FD = fm.BeamFlux("LBNF FD", LBNF_FD, h1, u1, anc1, [1, 0, 0], SCALE, GRID_LBNF)
h2 = target.run_target_stage(CFG["n_numi"], seed=21, length=1.2)
u2 = bl.make_copies(h2, CFG["copies"], seed=9)
NU = fm.BeamFlux("NuMI ND", bl.NUMI_LIKE, h2, u2, fm.beam_ancestry(h2), [1, 0, 0], SCALE, GRID_NUMI)
ATM = fm.AtmosFlux("ATM", atmos.run_atmos(CFG["n_atm"], seed=11))
say(f"model samples: LBNF {h1['n']} exit hadrons, NuMI {h2['n']}, atmospheric {ATM.anc.n} records "
    f"({time.time() - t0:.0f}s)")

# exact MC-statistical structure: A = G diag(w) per independent simulation unit (exit hadron, or
# atmospheric primary).  Covariances are A_mask A_mask'^T summed over model and nature samples;
# fluxes that share a sample (LBNF ND and FD) get their cross-covariance from the same A.
def A_of(G, w, units=None):
    A = G.multiply(w[None, :]).tocsr()
    if units is not None:
        U = __import__("scipy.sparse").sparse.csr_matrix((np.ones(units.size), (np.arange(units.size), units)),
                                                        shape=(units.size, int(units.max()) + 1))
        A = (A @ U).tocsr()
    return A


# nature samples (independent, larger), true beam configurations and primary offsets
def build_nature(k=0):
    """Independent 'nature' samples (seed offset k): fluxes and their per-unit MC matrices."""
    f = CFG["nature_factor"]
    h1n = target.run_target_stage(CFG["n_lbnf"] * f, seed=101 + 1000 * k, length=0.95)
    u1n = bl.make_copies(h1n, CFG["copies"], seed=107 + 1000 * k)
    w1n = h1n["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(h1n)))
    G_ND_n = fm.cache_to_G(bl.transport_cache(h1n, bl.Config(*THETA_TRUE["LBNF"]), u1n, bl.LBNF_LIKE), h1n["n"], ND.nb)
    G_FD_n = fm.cache_to_G(bl.transport_cache(h1n, bl.Config(*THETA_TRUE["LBNF"]), u1n, LBNF_FD), h1n["n"], FD.nb)
    h2n = target.run_target_stage(CFG["n_numi"] * f, seed=121 + 1000 * k, length=1.2)
    u2n = bl.make_copies(h2n, CFG["copies"], seed=109 + 1000 * k)
    w2n = h2n["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(h2n)))
    G_NU_n = fm.cache_to_G(bl.transport_cache(h2n, bl.Config(*THETA_TRUE["NuMI"]), u2n, bl.NUMI_LIKE), h2n["n"], NU.nb)
    atn = atmos.run_atmos(CFG["n_atm"] * f, seed=111 + 1000 * k)
    wan = atn["w0"] * np.exp(fd.nature_lnW(atn["anc"])) * fm.AtmosFlux("n", atn)._local_w(ATM_TRUE)
    nat = {"LBNF ND": G_ND_n @ w1n, "LBNF FD": G_FD_n @ w1n, "NuMI ND": G_NU_n @ w2n, "ATM": atn["G"] @ wan}
    A = {"LBNF ND": A_of(G_ND_n, w1n), "LBNF FD": A_of(G_FD_n, w1n), "NuMI ND": A_of(G_NU_n, w2n),
         "ATM": A_of(atn["G"], wan, atn["prim"])}
    return nat, A


z = np.zeros(fd.N_FIELD)
A_MODEL = {"LBNF ND": A_of(ND.G, ND.weights(z)), "LBNF FD": A_of(FD.G, FD.weights(z)),
           "NuMI ND": A_of(NU.G, NU.weights(z)), "ATM": A_of(ATM.G, ATM.weights(z), ATM.prim)}
NAT, A_NAT = build_nature(0)
A_MC = {k: [A_MODEL[k], A_NAT[k]] for k in A_MODEL}
say(f"nature samples built ({time.time() - t0:.0f}s)")

MODEL0 = {o.name: o.value(z, np.zeros(o.n_local)) for o in (ND, FD, NU, ATM)}
MASK = {"LBNF ND": analysis_mask(MODEL0["LBNF ND"], ND.ndet), "LBNF FD": analysis_mask(MODEL0["LBNF FD"], 1, 0.5, 8.0),
        "NuMI ND": analysis_mask(MODEL0["NuMI ND"], NU.ndet), "ATM": analysis_mask(MODEL0["ATM"], ATM.ndet)}
OBJ = {"LBNF ND": ND, "LBNF FD": FD, "NuMI ND": NU, "ATM": ATM}
GROUP = {"LBNF ND": "LBNF", "LBNF FD": "LBNF", "NuMI ND": "NuMI", "ATM": "ATM"}
GROUPS = {"LBNF": 3, "NuMI": 3, "ATM": 2, "norm:LBNF ND": 1, "norm:NuMI ND": 1, "norm:ATM": 1}
model = gf.GlobalModel(L, GROUPS)
say(f"analysis bins: " + ", ".join(f"{k} {int(m.sum())}" for k, m in MASK.items()) + f"  ({time.time() - t0:.0f}s)")
for k in OBJ:
    m = MASK[k]
    rel = (NAT[k] - MODEL0[k])[m] / MODEL0[k][m]
    say(f"  nature / base model - 1, {k:8s}: median {np.median(rel):+.3f}, range [{rel.min():+.3f}, {rel.max():+.3f}]")


def mc_cov(name, mask, name2=None, mask2=None):
    """Exact MC covariance (model + nature samples) between masked bins of name and name2."""
    name2 = name if name2 is None else name2
    mask2 = mask if mask2 is None else mask2
    out = 0.0
    for A1, A2 in zip(A_MC[name], A_MC[name2]):
        if A1.shape[1] != A2.shape[1]:
            continue                                   # different samples: no MC correlation
        out = out + (A1[np.flatnonzero(mask)] @ A2[np.flatnonzero(mask2)].T).toarray()
    return out


def mc_scalar(name, sel, name2=None, sel2=None):
    name2 = name if name2 is None else name2
    sel2 = sel if sel2 is None else sel2
    tot = 0.0
    for A1, A2 in zip(A_MC[name], A_MC[name2]):
        if A1.shape[1] != A2.shape[1]:
            continue
        v1 = np.asarray(A1[np.flatnonzero(sel)].sum(0)).ravel()
        v2 = np.asarray(A2[np.flatnonzero(sel2)].sum(0)).ravel()
        tot += float(v1 @ v2)
    return tot


# ===================================================================== S1
say("\n== S1 prior: hyperparameters from thin-target data, transfer to held-out energies and nuclei ==")
names = ["sigma", "l_x", "l_pT", "l_lnE", "l_lnA", "rho_ch", "nugget"]
sd_log = np.sqrt(np.clip(np.diag(hcov), 0, None))
for n_, v, s in zip(names, hyper.vec(), sd_log):
    say(f"  {n_:7s} = {v:.3f}  (x/ {np.exp(s):.2f})")
R["S1_hyper"] = dict(zip(names, map(float, hyper.vec())))
thin_ds = [gf.Dataset(t.name, "thin", t, t.y, t.C) for t in lib if t.in_fit]
held = [t for t in lib if not t.in_fit]
res_thin = gf.fit(model, thin_ds, "exact")
R["S1_transfer"] = {}
for t in lib:
    fx, Jx = model.eval([("thin", t, None, None)], res_thin.p)
    cov = res_thin.post_cov_of(Jx)
    c2, k = gf.chi2_modes(t.truth - fx, cov)
    R["S1_transfer"][t.name] = dict(in_fit=t.in_fit, chi2=c2, modes=k, rms_resid=float(np.sqrt(np.mean((t.truth - fx) ** 2))),
                                    post_sd=float(np.median(np.sqrt(np.diag(cov)))))
    say(f"  {t.name:30s} {'fit ' if t.in_fit else 'HELD'}  truth vs posterior: chi2 {c2:5.1f} / {k:2d} modes, "
        f"rms residual {R['S1_transfer'][t.name]['rms_resid']:.3f}, posterior sd {R['S1_transfer'][t.name]['post_sd']:.3f}")

# ===================================================================== S2
say("\n== S2 linearity: exact re-weighting vs footprint, field draws at k sigma ==")
rng = np.random.default_rng(22)
R["S2"] = {}
for name, o in OBJ.items():
    m = MASK[name]
    t0_ = np.zeros(o.n_local)
    J0 = o.jac_d(z, t0_)[m]
    JL = J0 @ L
    sd = np.sqrt((JL ** 2).sum(1))
    row = {}
    for k in (1, 2, 3):
        errs, rel = [], []
        for _ in range(8 if FAST else 20):
            d = k * (L @ rng.standard_normal(fd.N_FIELD))
            ex = (o.value(d, t0_) - MODEL0[name])[m]
            lin = J0 @ d
            errs.append(np.sqrt(np.mean(((ex - lin) / sd) ** 2)))
            rel.append(np.linalg.norm(ex - lin) / np.linalg.norm(lin))
        row[k] = dict(rms_err_in_prior_sigma=float(np.mean(errs)), rel_to_linear_shift=float(np.mean(rel)))
    R["S2"][name] = row
    say(f"  {name:8s} (prior sd median {np.median(sd / MODEL0[name][m]):.3f}): nonlinearity / prior sigma at 1, 2, 3 sigma = "
        + ", ".join(f"{row[k]['rms_err_in_prior_sigma']:.3f}" for k in (1, 2, 3))
        + "   (relative to the linear shift: " + ", ".join(f"{row[k]['rel_to_linear_shift']:.3f}" for k in (1, 2, 3)) + ")")
say("  local parameters at k sigma (exact response vs gradient, relative to the gradient's shift):")
R["S2_local"] = {}
for name, o in OBJ.items():
    m = MASK[name]
    Jt = o.jac_t(z, np.zeros(o.n_local))[m]
    out = []
    for j in range(o.n_local):
        vals = []
        for k in (1, 2, 3):
            e = np.zeros(o.n_local); e[j] = k
            ex = (o.value(z, e) - MODEL0[name])[m]
            lin = Jt[:, j] * k
            vals.append(float(np.linalg.norm(ex - lin) / max(np.linalg.norm(lin), 1e-300)))
        out.append(vals)
    R["S2_local"][name] = out
    say(f"    {name:8s} " + "; ".join(f"t{j}: " + ", ".join(f"{v:.3f}" for v in vals) for j, vals in enumerate(out)))

# ===================================================================== S3
say("\n== S3 prior footprint overlap: correlations induced by the shared field alone ==")


def scalar_jac(name, lo, hi, det=0, flav=None):
    o = OBJ[name]
    J = o.jac_d(z, np.zeros(o.n_local))
    sel = np.zeros(o.nb, bool)
    d = det if flav is None else atmos.det_index(flav, 0)
    sel[d * bl.NE:(d + 1) * bl.NE] = (EC >= lo) & (EC <= hi)
    return J[sel].sum(0), MODEL0[name][sel].sum()


scal = {"LBNF ND on-axis 1-5": scalar_jac("LBNF ND", 1, 5), "LBNF ND 20 m 0.4-1.5": scalar_jac("LBNF ND", 0.4, 1.5, det=4),
        "LBNF FD 1-5": scalar_jac("LBNF FD", 1, 5), "NuMI ND on-axis 2-6": scalar_jac("NuMI ND", 2, 6),
        "ATM nu_mu vert 0.5-5": scalar_jac("ATM", 0.5, 5, flav=0), "ATM nu_e vert 0.5-5": scalar_jac("ATM", 0.5, 5, flav=1)}
Js = np.array([v[0] / v[1] for v in scal.values()]) @ L
Cs = Js @ Js.T
rho = Cs / np.sqrt(np.outer(np.diag(Cs), np.diag(Cs)))
keys = list(scal)
R["S3"] = dict(names=keys, corr=rho.tolist(), sd=np.sqrt(np.diag(Cs)).tolist())
for i, k in enumerate(keys):
    say(f"  {k:22s} sd {np.sqrt(Cs[i, i]):.3f} | " + " ".join(f"{rho[i, j]:+.2f}" for j in range(len(keys))))
for lab, hv in (("l_lnA = 0.3", fd.Hyper(**{**hyper.__dict__, "lA": 0.3})),
                ("l_lnA = 0.1 (C and air nearly independent)", fd.Hyper(**{**hyper.__dict__, "lA": 0.1}))):
    Js2 = np.array([v[0] / v[1] for v in scal.values()]) @ fd.prior_sqrt(hv)
    C2 = Js2 @ Js2.T
    r2 = C2 / np.sqrt(np.outer(np.diag(C2), np.diag(C2)))
    R["S3"][lab] = r2.tolist()
    say(f"  with {lab}: corr(LBNF FD, ATM nu_mu) = {r2[2, 4]:+.2f}, corr(NuMI, ATM nu_mu) = {r2[3, 4]:+.2f}")

# ===================================================================== datasets


def flux_dataset(name, expo, rng=None, inject=None, disc=0.01):
    m = MASK[name]
    phi = NAT[name].copy()
    if inject is not None:
        phi = phi * inject
    phi = phi[m]
    n_k = expo * phi / phi.sum()
    C = np.diag(phi ** 2 / n_k) + np.diag((0.005 * phi) ** 2)      # statistics + uncorrelated detector shape
    y = phi.copy()
    if rng is not None:
        y = phi * np.exp(0.02 * rng.standard_normal()) + np.linalg.cholesky(C) @ rng.standard_normal(phi.size)
    # 2% detector normalisation: an explicit nuisance parameter, not a covariance term
    return gf.Dataset(name, "flux", OBJ[name], y, C, mask=m, group=GROUP[name], C_mc=mc_cov(name, m), disc=disc,
                      norm=0.02)


def thin_datasets(rng=None):
    out = []
    for t in lib:
        if not t.in_fit:
            continue
        y = t.truth if rng is None else t.truth + np.linalg.cholesky(t.C) @ rng.standard_normal(len(t.truth))
        out.append(gf.Dataset(t.name, "thin", t, y, t.C))
    return out


def make_targets(disc=0.01):
    def sel(name, lo, hi, det=0):
        s = np.zeros(OBJ[name].nb, bool)
        s[det * bl.NE:(det + 1) * bl.NE] = (EC >= lo) & (EC <= hi)
        return s & (MODEL0[name] > 0)

    fd_sel, nd_sel = sel("LBNF FD", 1, 5), sel("LBNF ND", 1, 5)
    amu, ae = sel("ATM", 0.5, 5, atmos.det_index(0, 0)), sel("ATM", 0.5, 5, atmos.det_index(1, 0))

    def ratio_var(n1, s1, n2, s2):
        a_, b_ = MODEL0[n1][s1].sum(), MODEL0[n2][s2].sum()
        return np.array([[mc_scalar(n1, s1) / b_ ** 2 + a_ ** 2 * mc_scalar(n2, s2) / b_ ** 4
                          - 2 * a_ * mc_scalar(n1, s1, n2, s2) / b_ ** 3]])

    T = [
        gf.Target("FD bins", "bins", FD, MASK["LBNF FD"], "LBNF", truth=NAT["LBNF FD"][MASK["LBNF FD"]],
                  C_mc=mc_cov("LBNF FD", MASK["LBNF FD"]), disc=disc),
        gf.Target("FD 1-5 GeV", "sum", FD, fd_sel, "LBNF", truth=np.array([NAT["LBNF FD"][fd_sel].sum()]),
                  C_mc=np.array([[mc_scalar("LBNF FD", fd_sel)]]), disc=disc),
        gf.Target("FD/ND 1-5 GeV", "ratio", FD, fd_sel, "LBNF", ND, nd_sel, "LBNF",
                  truth=np.array([NAT["LBNF FD"][fd_sel].sum() / NAT["LBNF ND"][nd_sel].sum()]),
                  C_mc=ratio_var("LBNF FD", fd_sel, "LBNF ND", nd_sel), disc=disc),
        gf.Target("ATM nu_mu vert", "sum", ATM, amu, "ATM", truth=np.array([NAT["ATM"][amu].sum()]),
                  C_mc=np.array([[mc_scalar("ATM", amu)]]), disc=disc),
        gf.Target("ATM nu_mu/nu_e vert", "ratio", ATM, amu, "ATM", ATM, ae, "ATM",
                  truth=np.array([NAT["ATM"][amu].sum() / NAT["ATM"][ae].sum()]),
                  C_mc=ratio_var("ATM", amu, "ATM", ae), disc=disc),
    ]
    return T


TARGETS = make_targets()
SCEN = {"beam": ["LBNF ND", "NuMI ND"], "beam+atm": ["LBNF ND", "NuMI ND", "ATM"]}


def evaluate(res, treatment, targets=TARGETS):
    out = {}
    for tg in targets:
        mean, cov = gf.predict(model, res, tg, linear=(treatment == "linear"))
        if tg.kind == "bins":
            c2, k = gf.chi2_modes(tg.truth - mean, cov)
            out[tg.name] = dict(chi2=c2, modes=k, sd_median=float(np.median(np.sqrt(np.diag(cov)) / tg.truth)))
        else:
            sd = float(np.sqrt(cov[0, 0]))
            out[tg.name] = dict(pull=float((mean[0] - tg.truth[0]) / sd), rel_sd=sd / float(tg.truth[0]),
                                rel_bias=float(mean[0] / tg.truth[0] - 1))
    return out


# ===================================================================== S4a closure
say("\n== S4a closure: pseudo-data from the model itself at a random field point and beam/primary offsets ==")
rng = np.random.default_rng(404)
p_cl = np.zeros(model.npar)
p_cl[:fd.N_FIELD] = 0.7 * rng.standard_normal(fd.N_FIELD)
for g, (a_, n_) in model.off.items():
    p_cl[a_:a_ + n_] = 0.0 if g.startswith("norm:") else rng.uniform(-1, 1, n_)
d_cl, t_cl = model.split(p_cl)
R["S4a"] = {}
for expo in (CFG["exposures"][0], CFG["exposures"][-1]):
    ds = []
    for t in lib:
        if t.in_fit:
            ds.append(gf.Dataset(t.name, "thin", t, t.M @ d_cl, t.C))
    for n_ in SCEN["beam+atm"]:
        o, m = OBJ[n_], MASK[n_]
        phi = o.value(d_cl, t_cl[GROUP[n_]])[m]
        C = np.diag(phi ** 2 / (expo * phi / phi.sum())) + np.diag((0.005 * phi) ** 2)
        ds.append(gf.Dataset(n_, "flux", o, phi, C, mask=m, group=GROUP[n_], C_mc=None, norm=0.02))
    for tr in ("linear", "exact"):
        res = gf.fit(model, ds, tr, max_iter=25)
        row = {}
        for tg in make_targets(0.0):
            tg.C_mc = None
            tg.truth = (gf.target_eval(model, tg, p_cl, need_jac=False)[0])
            mean, cov = gf.predict(model, res, tg, linear=(tr == "linear"))
            if tg.kind == "bins":
                c2, k = gf.chi2_modes(tg.truth - mean, cov); row[tg.name] = f"chi2 {c2:.1f}/{k}"
            else:
                row[tg.name] = f"pull {(mean[0] - tg.truth[0]) / np.sqrt(cov[0, 0]):+.2f}"
        R["S4a"][f"{expo:.0e}|{tr}"] = row
        say(f"  [{expo:.0e} {tr:6s}] it {res.iters:2d}  " + " | ".join(f"{k}: {v}" for k, v in row.items()))

# ===================================================================== S4
say("\n== S4 exposure scan (Asimov): bias as pull, precision as relative sd ==")
R["S4"] = {}
ASIMOV_P = {}
for scen, names_ in SCEN.items():
    for expo in CFG["exposures"]:
        ds = thin_datasets() + [flux_dataset(n_, expo) for n_ in names_]
        for tr in ("linear", "exact", "robust"):
            t1 = time.time()
            res = gf.fit(model, ds, tr, p_init=ASIMOV_P.get((scen, expo, "exact")))
            ASIMOV_P[(scen, expo, tr)] = res.p
            ev = evaluate(res, tr)
            chi = {k: v[0] / v[1] for k, v in res.chi2.items()}
            R["S4"][f"{scen}|{expo:.0e}|{tr}"] = dict(targets=ev, chi2_per_bin=chi, iters=res.iters)
            say(f"  [{scen:8s} {expo:.0e} {tr:6s}] it {res.iters:2d} ({time.time() - t1:4.1f}s)  "
                f"FD 1-5: pull {ev['FD 1-5 GeV']['pull']:+5.2f} sd {ev['FD 1-5 GeV']['rel_sd']:.4f} | "
                f"FD/ND: pull {ev['FD/ND 1-5 GeV']['pull']:+5.2f} sd {ev['FD/ND 1-5 GeV']['rel_sd']:.4f} | "
                f"FD bins chi2 {ev['FD bins']['chi2']:5.1f}/{ev['FD bins']['modes']} | "
                f"ATM mu: pull {ev['ATM nu_mu vert']['pull']:+5.2f} sd {ev['ATM nu_mu vert']['rel_sd']:.3f} | "
                f"ATM mu/e: pull {ev['ATM nu_mu/nu_e vert']['pull']:+5.2f} sd {ev['ATM nu_mu/nu_e vert']['rel_sd']:.4f} | "
                f"data chi2/bin " + ", ".join(f"{k} {v:.2f}" for k, v in chi.items() if k in OBJ))

# ===================================================================== S5
say("\n== S5 coverage: pseudo-experiments (scenario 'beam') ==")
R["S5"] = {}
for expo in (CFG["exposures"][1], CFG["exposures"][-1]):
    for tr in ("linear", "robust"):
        pulls = {"FD 1-5 GeV": [], "FD/ND 1-5 GeV": [], "ATM nu_mu vert": []}
        chis = []
        t1 = time.time()
        for i in range(CFG["n_pe"]):
            rng = np.random.default_rng(1000 + i)
            ds = thin_datasets(rng) + [flux_dataset(n_, expo, rng) for n_ in SCEN["beam"]]
            res = gf.fit(model, ds, tr, p_init=ASIMOV_P.get(("beam", expo, "exact")))
            ev = evaluate(res, tr)
            for k in pulls:
                pulls[k].append(ev[k]["pull"])
            chis.append(ev["FD bins"]["chi2"] / ev["FD bins"]["modes"])
        out = {k: dict(mean=float(np.mean(v)), rms=float(np.sqrt(np.mean(np.square(v)))),
                       cover68=float(np.mean(np.abs(v) < 1))) for k, v in pulls.items()}
        out["FD bins chi2/K mean"] = float(np.mean(chis))
        out["raw"] = {k: list(map(float, v)) for k, v in pulls.items()}
        R["S5"][f"{expo:.0e}|{tr}"] = out
        say(f"  [{expo:.0e} {tr:6s}] {CFG['n_pe']} PE ({time.time() - t1:.0f}s): " + " | ".join(
            f"{k}: mean {v['mean']:+.2f} rms {v['rms']:.2f} in 1 sd {v['cover68']:.2f}" for k, v in out.items()
            if isinstance(v, dict) and k != "raw")
            + f" | FD bins chi2/K {out['FD bins chi2/K mean']:.2f}")

# ===================================================================== S5b
say("\n== S5b independent 'nature' samples: is the residual bias a fixed MC fluctuation? (highest exposure, Asimov) ==")
R["S5b"] = {}
NAT0, ANAT0 = NAT, A_NAT
n_rep = 2 if FAST else 5
for k in range(n_rep):
    if k > 0:
        NAT, A_NAT = build_nature(k)
        A_MC = {kk: [A_MODEL[kk], A_NAT[kk]] for kk in A_MODEL}
    TG = make_targets()
    for scen in ("beam", "beam+atm"):
        ds = thin_datasets() + [flux_dataset(n_, CFG["exposures"][-1]) for n_ in SCEN[scen]]
        res = gf.fit(model, ds, "robust", p_init=ASIMOV_P.get((scen, CFG["exposures"][-1], "exact")))
        ev = evaluate(res, "robust", TG)
        R["S5b"][f"{k}|{scen}"] = ev
        say(f"  nature sample {k} [{scen:8s}] FD 1-5 pull {ev['FD 1-5 GeV']['pull']:+.2f} | FD/ND pull {ev['FD/ND 1-5 GeV']['pull']:+.2f} | "
            f"ATM mu pull {ev['ATM nu_mu vert']['pull']:+.2f} | ATM mu/e pull {ev['ATM nu_mu/nu_e vert']['pull']:+.2f} | FD bins chi2/K "
            f"{ev['FD bins']['chi2'] / ev['FD bins']['modes']:.2f}")
for scen in ("beam", "beam+atm"):
    for tname in ("FD 1-5 GeV", "FD/ND 1-5 GeV", "ATM nu_mu vert"):
        v = [R["S5b"][f"{k}|{scen}"][tname]["pull"] for k in range(n_rep)]
        say(f"  [{scen:8s}] {tname:15s}: mean pull over nature samples {np.mean(v):+.2f}, rms {np.sqrt(np.mean(np.square(v))):.2f}")
NAT, A_NAT = NAT0, ANAT0
A_MC = {kk: [A_MODEL[kk], A_NAT[kk]] for kk in A_MODEL}
TARGETS = make_targets()

# ===================================================================== S6
say("\n== S6 tension: NuMI-like flux distorted around 2.5 GeV (a 'focusing' effect no shared parameter describes) ==")
expo = CFG["exposures"][-2]
R["S6"] = {}
ds0 = thin_datasets() + [flux_dataset("LBNF ND", expo), flux_dataset("NuMI ND", expo)]
res0 = gf.fit(model, ds0, "exact", p_init=ASIMOV_P.get(("beam", expo, "exact")))
loo0 = gf.loo_predictive(model, ds0, len(ds0) - 1, "exact", p_init=res0.p)
R["S6"]["no injection"] = dict(loo_numi=dict(chi2=loo0[0], modes=loo0[1]))
say(f"  no injection: NuMI leave-one-out predictive chi2/K {loo0[0] / loo0[1]:.2f} ({loo0[1]} modes)")
for amp in (0.05, 0.10):
    inj = 1 + amp * np.tile(np.exp(-0.5 * ((np.log(EC) - np.log(2.5)) / 0.25) ** 2), NU.ndet)
    for tr in ("exact", "robust"):
        ds = thin_datasets() + [flux_dataset("LBNF ND", expo), flux_dataset("NuMI ND", expo, inject=inj)]
        res = gf.fit(model, ds, tr, p_init=ASIMOV_P.get(("beam", expo, "exact")))
        ev = evaluate(res, tr)
        loo = {ds[k].name: gf.loo_predictive(model, ds, k, tr, p_init=res.p) for k in (len(ds) - 2, len(ds) - 1)}
        R["S6"][f"{amp:.2f}|{tr}"] = dict(targets=ev, chi2_per_bin={k: v[0] / v[1] for k, v in res.chi2.items()},
                                          loo={k: dict(chi2=v[0], modes=v[1]) for k, v in loo.items()})
        say(f"  [+{100 * amp:.0f}%, {expo:.0e}, {tr:6s}] data chi2/bin NuMI {res.chi2['NuMI ND'][0] / res.chi2['NuMI ND'][1]:.2f}, "
            f"LBNF ND {res.chi2['LBNF ND'][0] / res.chi2['LBNF ND'][1]:.2f} | leave-one-out chi2/K: "
            + ", ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in loo.items())
            + f" | FD 1-5 pull {ev['FD 1-5 GeV']['pull']:+.2f}, FD/ND pull {ev['FD/ND 1-5 GeV']['pull']:+.2f}")

# ===================================================================== S7
say("\n== S7 sensitivity at the highest exposure, robust treatment ==")
R["S7"] = {}
expo = CFG["exposures"][-1]
variants = {"fitted hyperparameters": (hyper, 0.01), "l_lnA = 0.3 (C-air correlation 0.82)": (fd.Hyper(**{**hyper.__dict__, "lA": 0.3}), 0.01),
            "l_lnE halved": (fd.Hyper(**{**hyper.__dict__, "lE": hyper.lE / 2}), 0.01),
            "discrepancy 0.5%": (hyper, 0.005), "discrepancy 2%": (hyper, 0.02)}
variants["l_lnA = 0.1 (C and air nearly independent)"] = (fd.Hyper(**{**hyper.__dict__, "lA": 0.1}), 0.01)
for (vname, (hv, disc)), scen in [(v, sc) for sc in ("beam", "beam+atm") for v in variants.items()]:
    mdl = gf.GlobalModel(fd.prior_sqrt(hv), GROUPS)
    ds = thin_datasets() + [flux_dataset(n_, expo, disc=disc) for n_ in SCEN[scen]]
    model_bak, model = model, mdl
    res = gf.fit(model, ds, "robust")
    ev = evaluate(res, "robust", make_targets(disc))
    model = model_bak
    R["S7"][f"{scen}|{vname}"] = ev
    say(f"  [{scen:8s}] {vname:42s} FD 1-5: pull {ev['FD 1-5 GeV']['pull']:+.2f} sd {ev['FD 1-5 GeV']['rel_sd']:.4f} | "
        f"FD/ND: pull {ev['FD/ND 1-5 GeV']['pull']:+.2f} sd {ev['FD/ND 1-5 GeV']['rel_sd']:.4f} | "
        f"ATM mu: pull {ev['ATM nu_mu vert']['pull']:+.2f} sd {ev['ATM nu_mu vert']['rel_sd']:.3f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ex = CFG["exposures"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, tname in zip(axs[:2], ("FD 1-5 GeV", "FD/ND 1-5 GeV")):
        for tr, sty in (("linear", "C3o-"), ("exact", "C0s-"), ("robust", "C2^-")):
            ax.plot(ex, [abs(R["S4"][f"beam|{e:.0e}|{tr}"]["targets"][tname]["pull"]) for e in ex], sty, label=tr)
        ax.axhline(1, color="0.6", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("events per near-detector dataset"); ax.set_ylabel("|bias| / predicted sd"); ax.set_title(tname)
    for tname, sty in (("FD 1-5 GeV", "C0-"), ("FD/ND 1-5 GeV", "C1-"), ("ATM nu_mu vert", "C2-")):
        for scen, ls in (("beam", "-"), ("beam+atm", ":")):
            axs[2].plot(ex, [R["S4"][f"{scen}|{e:.0e}|robust"]["targets"][tname]["rel_sd"] for e in ex], sty[:2] + ls,
                        label=f"{tname} ({scen})")
    axs[2].set_xscale("log"); axs[2].set_yscale("log"); axs[2].set_xlabel("events per near-detector dataset")
    axs[2].set_ylabel("predicted relative sd (robust)"); axs[2].set_title("precision")
    axs[0].legend(frameon=False, fontsize=8); axs[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exposure_scan.png"), dpi=130); plt.close(fig)
    say("figure written: results/global/exposure_scan.png")
except ImportError:
    pass

say(f"\ntotal time {time.time() - t0:.0f}s")
with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(R, fh, indent=1, default=float)
with open(os.path.join(OUT, "log.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
