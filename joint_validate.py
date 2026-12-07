"""Build and validate the joint flux error model for two facilities and three runs.

  LBNF-like facility, two runs sharing hadrons and alignment:  "LBNF 293 kA" (I = 1.000), "LBNF 280 kA" (I = 0.955)
  NuMI-like facility, one run, its own target sample:          "NuMI ME" (I = 1.000)
  Both use the SAME hadron-production database (shared nu ids).

Checks, each against an independent brute-force calculation:
  V1 hadron production  Jacobian covariance J J^T  vs  event-by-event throws applied to both facilities at once
  V2 beam configuration quadratic moments (mean shift, covariance) vs  re-tracking at configurations drawn from the priors
  V3 joint coverage      chi2 of brute-force (theta + nu) samples in the model's eigenbasis
  V4 MC statistics       bootstrap errors vs an independent target-stage sample; per-bin sum(w^2) for comparison
  V5 interpolating covariances (what not to do) vs propagating responses, at an off-node configuration

Usage:  python -I joint_validate.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

np.seterr(all="ignore")

from hpmorph import beamline as bl  # noqa: E402
from hpmorph import hadprod as hp  # noqa: E402
from hpmorph import joint as jm  # noqa: E402
from hpmorph import kernel as kn  # noqa: E402
from hpmorph import release as rl  # noqa: E402
from hpmorph import target  # noqa: E402

FAST = "--fast" in sys.argv
N1, N2 = (60_000, 50_000) if FAST else (200_000, 150_000)
COPIES = 2 if FAST else 4
N_BOOT = 60 if FAST else 200
N_HOLD = 3 if FAST else 8
N_NU = 150 if FAST else 400
N_TH = 40 if FAST else 150
N_NOISE = 3 if FAST else 10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "joint")
os.makedirs(OUT, exist_ok=True)
log = []
R = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def corr(C):
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


# ------------------------------------------------------------------ 1. build
t0 = time.time()
model = hp.HPModel(hp.make_na61())
say(f"hadron-production database {jm.database_version(model)}: {hp.NB} NA61 bins -> "
    f"{hp.NB} eigenvectors + {hp.NU} uncovered parameters = {hp.NB + hp.NU} shared nu ids")

h1 = target.run_target_stage(N1, seed=1, length=0.95)
u1 = bl.make_copies(h1, COPIES, seed=7)
lbnf = jm.Facility(
    "LBNF-like", bl.LBNF_LIKE, h1, u1,
    grid_axes=[[0.93, 0.955, 0.98, 1.0, 1.02], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]],
    prior=jm.ThetaPrior(sigma_common=np.array([0.005, 0.0010, 0.005]),
                        sigma_run=np.array([0.003, 0.0003, 0.001])),
    runs=[jm.Run("LBNF 293 kA", np.array([1.0, 0.0, 0.0])),
          jm.Run("LBNF 280 kA", np.array([0.955, 0.0, 0.0]))],
    model=model, log=say)
say(f"LBNF-like: {h1['n']} exit hadrons x {COPIES} copies, {len(lbnf.grid.points)} grid nodes, "
    f"{lbnf.NR} kernel rows x {bl.LBNF_LIKE.ndet} positions ({time.time() - t0:.0f}s)")

t0 = time.time()
h2 = target.run_target_stage(N2, seed=21, length=1.2)
u2 = bl.make_copies(h2, COPIES, seed=9)
numi = jm.Facility(
    "NuMI-like", bl.NUMI_LIKE, h2, u2,
    grid_axes=[[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]],
    prior=jm.ThetaPrior(sigma_common=np.array([0.005, 0.0010, 0.005]),
                        sigma_run=np.array([0.003, 0.0003, 0.001])),
    runs=[jm.Run("NuMI ME", np.array([1.0, 0.0, 0.0]))],
    model=model, log=say)
say(f"NuMI-like: {h2['n']} exit hadrons x {COPIES} copies, {len(numi.grid.points)} grid nodes ({time.time() - t0:.0f}s)")

t0 = time.time()
rels = [lbnf.release(N_BOOT, N_HOLD, seed=1), numi.release(N_BOOT, N_HOLD, seed=2)]
for rel in rels:
    rl.save(rel, os.path.join(OUT, f"release_{rel['facility']}.npz"))
rels = [rl.load(os.path.join(OUT, f"release_{f}.npz")) for f in ("LBNF-like", "NuMI-like")]
A = rl.assemble(rels)
say(f"releases written and re-read; joint vector {A['C'].shape[0]} bins ({time.time() - t0:.0f}s)")

facs = [lbnf, lbnf, numi]
runs = [lbnf.runs[0], lbnf.runs[1], numi.runs[0]]
sl = []
s0 = 0
for f in facs:
    sl.append(slice(s0, s0 + f.nb)); s0 += f.nb

# analysis mask: 0.3-10 GeV and > 1% of that position's peak, per run
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
MASK = np.zeros(A["C"].shape[0], bool)
for f, s in zip(facs, sl):
    nom = A["nominal"][s].reshape(f.geo.ndet, bl.NE) / np.diff(bl.E_EDGES)
    m = ((ec >= 0.3) & (ec <= 10))[None, :] & (nom > 0.01 * nom.max(1, keepdims=True))
    MASK[s] = m.ravel()
# merged-energy binning (4 fine bins -> 1) for the beam-configuration checks: a neutrino that
# migrates by one fine bin under a small configuration change mostly stays inside a merged bin
MERGE = 4
rows_rb, MASK_C, sl_c = [], [], []
c0 = 0
for f, s in zip(facs, sl):
    for d in range(f.geo.ndet):
        for g in range(bl.NE // MERGE):
            v = np.zeros(A["C"].shape[0])
            fine = s.start + d * bl.NE + g * MERGE + np.arange(MERGE)
            v[fine] = 1.0
            rows_rb.append(v)
            MASK_C.append(MASK[fine].mean() >= 0.5)
    n_c = f.geo.ndet * (bl.NE // MERGE)
    sl_c.append(slice(c0, c0 + n_c)); c0 += n_c
Rb = np.array(rows_rb); MASK_C = np.array(MASK_C)
names = ["LBNF 293", "LBNF 280", "NuMI"]
say(f"analysis bins: {MASK.sum()} ({', '.join(f'{n}: {MASK[s].sum()}' for n, s in zip(names, sl))})")

# breakdown at the on-axis peak of each run
say("\nUncertainty at the on-axis peak, by source (fraction of flux)")
R["breakdown"] = {}
for n, f, s in zip(names, facs, sl):
    nom = A["nominal"][s].reshape(f.geo.ndet, bl.NE)
    k = s.start + int(np.argmax(nom[0] / np.diff(bl.E_EDGES)))
    row = {p: float(np.sqrt(A["parts"][p][k, k]) / A["nominal"][k]) for p in A["parts"]}
    row["total"] = float(np.sqrt(A["C"][k, k]) / A["nominal"][k])
    row["theta mean shift"] = float(A["mean_shift"][k] / A["nominal"][k])
    row["E_peak"] = float(ec[k - s.start])
    R["breakdown"][n] = row
    say(f"  {n:9s} E={row['E_peak']:.2f} GeV: nu {row['nu']:.4f}  theta {row['theta']:.4f}  stat {row['stat']:.4f}  "
        f"interp {row['interp']:.4f}  total {row['total']:.4f}  theta mean shift {row['theta mean shift']:+.5f}")

# ------------------------------------------------ helpers for the comparisons
blocks = {"within run": [], "LBNF 293 x LBNF 280": [(0, 1)], "LBNF x NuMI": [(0, 2), (1, 2)]}


def compare(C_model, samples, label, store=None, Rb=None):
    """Compare a model covariance with a brute-force sample covariance on the analysis bins.

    Rb: optional rebinning matrix (merged energy bins), applied to both."""
    mask, slices = (MASK, sl) if Rb is None else (MASK_C, sl_c)
    if Rb is not None:
        C_model = Rb @ C_model @ Rb.T
        samples = samples @ Rb.T
    S = np.cov(samples, rowvar=False)
    N = samples.shape[0]
    m = mask & (np.diag(C_model) > 0) & (np.diag(S) > 0)
    sd_ratio = np.sqrt(np.diag(C_model)[m] / np.diag(S)[m])
    rho_m, rho_s = corr(C_model), corr(S)
    out = dict(sd_ratio_median=float(np.median(sd_ratio)),
               sd_ratio_p05=float(np.percentile(sd_ratio, 5)), sd_ratio_p95=float(np.percentile(sd_ratio, 95)),
               sd_ratio_precision=float(1 / np.sqrt(2 * N)))
    say(f"  {label}: sd(model)/sd(brute force) median {out['sd_ratio_median']:.3f} "
        f"[5-95%: {out['sd_ratio_p05']:.3f}, {out['sd_ratio_p95']:.3f}]  (sampling precision ~{out['sd_ratio_precision']:.3f})")
    for bname, pairs in blocks.items():
        if bname == "within run":
            pairs = [(i, i) for i in range(3)]
        dr, rm = [], []
        for a, b in pairs:
            ma, mb = m[slices[a]], m[slices[b]]
            blk_m = rho_m[slices[a], slices[b]][np.ix_(ma, mb)]
            blk_s = rho_s[slices[a], slices[b]][np.ix_(ma, mb)]
            if a == b:
                iu = np.triu_indices(blk_m.shape[0], 1)
                blk_m, blk_s = blk_m[iu], blk_s[iu]
            dr.append((blk_m - blk_s).ravel()); rm.append(blk_m.ravel())
        dr = np.concatenate(dr); rm = np.concatenate(rm)
        noise = float(np.sqrt(np.mean((1 - rm ** 2) ** 2) / N))
        out[bname] = dict(mean_abs_rho=float(np.mean(np.abs(rm))), rms_delta_rho=float(np.sqrt(np.mean(dr ** 2))),
                          expected_noise=noise)
        say(f"    {bname:22s} mean |rho| {np.mean(np.abs(rm)):.3f}   rms(rho_model - rho_bf) {np.sqrt(np.mean(dr ** 2)):.3f}"
            f"   (sampling noise ~{noise:.3f})")
    if store is not None:
        R[store] = out
    return S


# --------------------------------------------------------- V1 hadron production
say(f"\nV1 hadron production: J J^T vs {N_NU} event-by-event throws, the SAME throw applied to both facilities")
rng = np.random.default_rng(1001)
caches = [lbnf.cache[int(np.flatnonzero(lbnf.coeffs(r.theta0, r))[0])] for r in lbnf.runs] + \
         [numi.cache[int(np.flatnonzero(numi.coeffs(numi.runs[0].theta0, numi.runs[0]))[0])]]
hs = [h1, h1, h2]
W0s = [lbnf.W0, lbnf.W0, numi.W0]
direct_nom = np.concatenate([kn.direct_from_cache(c, h, h["w0"] * w).ravel() for c, h, w in zip(caches, hs, W0s)])
sep = np.abs(direct_nom - A["nominal"])[MASK] / A["nominal"][MASK]
say(f"  separability at nominal: |model - event-by-event| / flux median {np.median(sep):.4f}, 95% {np.percentile(sep, 95):.4f}")
thr = []
for _ in range(N_NU):
    pt = model.throw(rng)
    W = {id(h1): model.weights(h1, pt), id(h2): model.weights(h2, pt)}
    thr.append(np.concatenate([kn.direct_from_cache(c, h, h["w0"] * W[id(h)]).ravel() for c, h in zip(caches, hs)]))
thr = np.array(thr)
compare(A["parts"]["nu"], thr, "nu block", store="V1")

# ------------------------------------------------------- V2/V3 beam config + joint
say(f"\nV2 beam configuration: quadratic moments vs re-tracking at {N_TH} configurations drawn from the priors")
rng = np.random.default_rng(2002)
th_only, joint_s = [], []
t0 = time.time()
for t in range(N_TH):
    offs_l = lbnf.prior.sample(rng, 2)
    offs_n = numi.prior.sample(rng, 1)
    pt = model.throw(rng)
    W = {id(h1): model.weights(h1, pt), id(h2): model.weights(h2, pt)}
    a, b = [], []
    for f, r, h, off, w0 in zip(facs, runs, hs, offs_l + offs_n, W0s):
        c = bl.transport_cache(h, bl.Config(*(r.theta0 + off)), f.udec, f.geo)
        a.append(kn.direct_from_cache(c, h, h["w0"] * w0).ravel())
        b.append(kn.direct_from_cache(c, h, h["w0"] * W[id(h)]).ravel())
    th_only.append(np.concatenate(a)); joint_s.append(np.concatenate(b))
th_only, joint_s = np.array(th_only), np.array(joint_s)
say(f"  ({time.time() - t0:.0f}s)")

# statistical noise of a re-tracked shift (bin migration with common random numbers)
rng_n = np.random.default_rng(3003)
noise = np.zeros_like(direct_nom)
for f, r, h, s in zip(facs, runs, hs, sl):
    e2 = np.zeros(f.nb)
    for _ in range(N_NOISE):
        off = rng_n.multivariate_normal(np.zeros(3), f.prior.block(True))
        _, e = bl.direct_shift(h, bl.Config(*(r.theta0 + off)), bl.Config(*r.theta0), f.udec, h["w0"] * f.W0, f.geo)
        e2 += e.ravel() ** 2 / N_NOISE
    noise[s] = e2

# (a) the propagation formula alone, exactly: sample theta from the priors through the
#     interpolated response itself (no MC noise) and compare with the closed-form moments
rng_p = np.random.default_rng(4004)
NP = 20000
poly = np.zeros((NP, A["C"].shape[0]))
for t in range(NP):
    offs = lbnf.prior.sample(rng_p, 2) + numi.prior.sample(rng_p, 1)
    poly[t] = np.concatenate([f.flux(r.theta0 + o, r) for f, r, o in zip(facs, runs, offs)])
pm = poly.mean(0) - A["nominal"]
Sp = np.cov(poly, rowvar=False)
m = MASK & (np.diag(Sp) > 0)
R["V2a"] = dict(
    sd_ratio_median=float(np.median(np.sqrt(np.diag(A["parts"]["theta"])[m] / np.diag(Sp)[m]))),
    sd_ratio_range=[float(np.min(np.sqrt(np.diag(A["parts"]["theta"])[m] / np.diag(Sp)[m]))),
                    float(np.max(np.sqrt(np.diag(A["parts"]["theta"])[m] / np.diag(Sp)[m])))],
    max_abs_drho=float(np.max(np.abs(corr(A["parts"]["theta"])[np.ix_(m, m)] - corr(Sp)[np.ix_(m, m)]))),
    mean_shift_rel_err_median=float(np.median(np.abs(pm[m] - A["mean_shift"][m]) / np.sqrt(np.diag(Sp)[m] / NP))),
    # what an analysis sees: the effect of the Taylor truncation on the TOTAL uncertainty
    total_sd_rel_diff_max=float(np.max(np.abs(np.sqrt(np.diag(A["C"] - A["parts"]["theta"] + Sp)[m])
                                              - np.sqrt(np.diag(A["C"])[m])) / np.sqrt(np.diag(A["C"])[m]))))
say(f"  (a) closed-form moments vs {NP} theta samples through the same response: sd ratio median "
    f"{R['V2a']['sd_ratio_median']:.4f} [{R['V2a']['sd_ratio_range'][0]:.4f}, {R['V2a']['sd_ratio_range'][1]:.4f}], "
    f"max |d rho| {R['V2a']['max_abs_drho']:.3f}, mean shift within {R['V2a']['mean_shift_rel_err_median']:.2f} "
    f"standard errors (median)")
say(f"      effect on the total uncertainty: at most {100 * R['V2a']['total_sd_rel_diff_max']:.2f}% of it in any bin")

# (b) the response itself: re-tracked brute force, on merged energy bins
say(f"  (b) model vs re-tracked brute force, energy bins merged by {MERGE}:")
dmean = (th_only.mean(0) - direct_nom) @ Rb.T
se = np.sqrt((th_only @ Rb.T).var(0) / N_TH)
msh = Rb @ A["mean_shift"]
m = MASK_C & (se > 0)
pull_mean = (dmean - msh)[m] / se[m]
R["V2_mean"] = dict(rms_pull=float(np.sqrt(np.mean(pull_mean ** 2))),
                    rms_pull_if_no_shift=float(np.sqrt(np.mean((dmean[m] / se[m]) ** 2))))
say(f"  mean shift 1/2 tr(H S): rms pull vs brute-force mean {R['V2_mean']['rms_pull']:.2f} "
    f"(would be {R['V2_mean']['rms_pull_if_no_shift']:.2f} if the shift were ignored)")
compare(A["parts"]["theta"] + A["parts"]["interp"], th_only, "theta block", store="V2", Rb=Rb)
lin_only = np.zeros_like(A["C"])
s0 = 0
for rel in rels:
    Rr, nb = rel["nominal"].shape
    Sfull = np.block([[np.diag(rel["sigma_common"] ** 2) + (np.diag(rel["sigma_run"] ** 2) if a == b else 0)
                       for b in range(Rr)] for a in range(Rr)])
    Bbig = np.zeros((Rr * nb, 3 * Rr))
    for a in range(Rr):
        Bbig[a * nb:(a + 1) * nb, 3 * a:3 * a + 3] = rel["b"][a]
    lin_only[s0:s0 + Rr * nb, s0:s0 + Rr * nb] = Bbig @ Sfull @ Bbig.T
    s0 += Rr * nb
compare(lin_only + A["parts"]["interp"], th_only, "theta block, gradient only (no Hessian)",
        store="V2_linear_only", Rb=Rb)
compare(A["parts"]["theta"] + A["parts"]["interp"] + np.diag(noise), th_only,
        "theta block, fine bins (model + bin-migration noise)", store="V2_fine")

say(f"\nV3 joint coverage: {N_TH} brute-force samples with theta AND nu varied together (merged bins)")
Cj = A["parts"]["nu"] + A["parts"]["theta"] + A["parts"]["interp"]
compare(Cj, joint_s, "joint (nu + theta)", store="V3_cov", Rb=Rb)
Cjc = Rb @ Cj @ Rb.T
idx = np.flatnonzero(MASK_C)
w, V = np.linalg.eigh(Cjc[np.ix_(idx, idx)])
order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
K = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.995) + 1)
mu = Rb @ (A["mean_shift"] + direct_nom)          # brute force shares the MC sample: centre on its nominal
z = (joint_s @ Rb.T - mu)[:, idx] @ V[:, :K] / np.sqrt(w[:K])
chi2 = (z ** 2).sum(1)
from math import sqrt  # noqa: E402
q95 = K * (1 - 2 / (9 * K) + 1.645 * sqrt(2 / (9 * K))) ** 3          # Wilson-Hilferty
R["V3"] = dict(K=K, chi2_over_K_mean=float(chi2.mean() / K), frac_above_95=float(np.mean(chi2 > q95)),
               per_mode_var_min=float((z ** 2).mean(0).min()), per_mode_var_max=float((z ** 2).mean(0).max()),
               per_mode_var_first5=[float(x) for x in (z ** 2).mean(0)[:5]])
say(f"  top {K} eigenmodes (99.5% of variance): mean chi2/K = {chi2.mean() / K:.2f} (expect 1), "
    f"fraction above the 95% quantile = {np.mean(chi2 > q95):.3f} (expect 0.05)")
say(f"  whitened variance of the 5 leading modes: {', '.join(f'{x:.2f}' for x in R['V3']['per_mode_var_first5'])} "
    f"(expect 1 +- {np.sqrt(2 / N_TH):.2f})")

# ------------------------------------------------------------- V4 statistics
say("\nV4 MC statistics: bootstrap vs an independent target-stage sample (LBNF-like runs)")
h1b = target.run_target_stage(N1, seed=101, length=0.95)
u1b = bl.make_copies(h1b, COPIES, seed=107)
rowb, NRb = kn.row_index(h1b, kn.COARSE)
W0b = model.weights(h1b, model.nominal())
nb_ = kn.hadron_yield(h1b, rowb, NRb, W0b)
indep = np.concatenate([kn.fold(kn.build_kernel(h1b, bl.Config(*r.theta0), u1b, rowb, NRb), nb_).ravel()
                        for r in lbnf.runs])
s_l = slice(0, 2 * lbnf.nb)
diff = (indep - A["nominal"][s_l])
sd_boot = np.sqrt(np.diag(A["parts"]["stat"])[s_l])
sw2 = np.concatenate([bl.direct_flux(h1, bl.Config(*r.theta0), u1, lbnf.W0)[1].ravel() for r in lbnf.runs])
m = MASK[s_l] & (sd_boot > 0)
pb = diff[m] / (np.sqrt(2) * sd_boot[m])
ps = diff[m] / (np.sqrt(2) * sw2[m])
cs = corr(A["parts"]["stat"])
pk = [int(np.argmax(A["nominal"][s].reshape(-1, bl.NE)[0] / np.diff(bl.E_EDGES))) for s in sl[:2]]
R["V4"] = dict(rms_pull_bootstrap=float(np.sqrt(np.mean(pb ** 2))), rms_pull_sumw2=float(np.sqrt(np.mean(ps ** 2))),
               sd_boot_over_sumw2_median=float(np.median(sd_boot[m] / sw2[m])),
               stat_corr_293_280_at_peak=float(cs[sl[0].start + pk[0], sl[1].start + pk[1]]))
say(f"  rms of (independent - nominal)/(sqrt2 sigma): bootstrap {R['V4']['rms_pull_bootstrap']:.2f}, "
    f"per-bin sum(w^2) {R['V4']['rms_pull_sumw2']:.2f}  (expect 1)")
say(f"  bootstrap sigma / sum(w^2) sigma median {R['V4']['sd_boot_over_sumw2_median']:.2f}: decay copies of one hadron are not independent")
say(f"  statistical correlation between the 293 kA and 280 kA on-axis peaks: {R['V4']['stat_corr_293_280_at_peak']:.2f} "
    f"(same hadrons); between facilities: 0 (independent samples)")

# -------------------------------------------- V5 never interpolate covariances
say("\nV5 at an off-node configuration (I = 0.99, horn-1 x = +1.5 mm, target z = +15 mm), LBNF 293 kA")
r0 = lbnf.runs[0]
th = np.array([0.99, 0.0015, 0.015])
c = lbnf.coeffs(th, r0)
nz = np.flatnonzero(np.abs(c) > 1e-12)
J_prop = lbnf.jacobian_nu(r0, th)
C_prop = J_prop @ J_prop.T
C_naive = np.zeros_like(C_prop)
for i in nz:
    Ji = np.tensordot(lbnf.T[i], lbnf.dn, axes=(0, 0)).reshape(lbnf.nb, -1)
    C_naive += c[i] * (Ji @ Ji.T)
cache_t = bl.transport_cache(h1, bl.Config(*th), u1, bl.LBNF_LIKE)
rng = np.random.default_rng(5005)
bf = []
for _ in range(N_NU):
    W = model.weights(h1, model.throw(rng))
    bf.append(kn.direct_from_cache(cache_t, h1, h1["w0"] * W).ravel())
S_bf = np.cov(np.array(bf), rowvar=False)
m = MASK[sl[0]] & (np.diag(S_bf) > 0)
ev = np.linalg.eigvalsh(C_naive[np.ix_(m, m)])
rp = np.sqrt(np.diag(C_prop)[m] / np.diag(S_bf)[m])
rn = np.sqrt(np.clip(np.diag(C_naive)[m], 0, None) / np.diag(S_bf)[m])
rho_p, rho_n, rho_b = corr(C_prop)[np.ix_(m, m)], corr(C_naive)[np.ix_(m, m)], corr(S_bf)[np.ix_(m, m)]
iu = np.triu_indices(m.sum(), 1)
R["V5"] = dict(n_negative_coefficients=int((c[nz] < 0).sum()), n_nodes=int(len(nz)),
               naive_min_eig_over_max=float(ev.min() / ev.max()), naive_n_negative_eig=int((ev < -1e-12 * ev.max()).sum()),
               sd_ratio_propagated=[float(np.median(rp)), float(rp.min()), float(rp.max())],
               sd_ratio_interpolated=[float(np.median(rn)), float(rn.min()), float(rn.max())],
               rms_drho_propagated=float(np.sqrt(np.mean((rho_p - rho_b)[iu] ** 2))),
               rms_drho_interpolated=float(np.sqrt(np.mean((rho_n - rho_b)[iu] ** 2))))
say(f"  {len(nz)} nodes, {R['V5']['n_negative_coefficients']} with negative coefficients")
say(f"  propagated J(theta) J(theta)^T: sd/sd_bf median {np.median(rp):.3f} [{rp.min():.3f}, {rp.max():.3f}], "
    f"rms d(rho) {R['V5']['rms_drho_propagated']:.3f}")
say(f"  interpolated sum c_i C_i:       sd/sd_bf median {np.median(rn):.3f} [{rn.min():.3f}, {rn.max():.3f}], "
    f"rms d(rho) {R['V5']['rms_drho_interpolated']:.3f}; min eigenvalue / max = {R['V5']['naive_min_eig_over_max']:.2e} "
    f"({R['V5']['naive_n_negative_eig']} negative)")

# ---------------------------------------------------------------- figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import _log_axis

    # correlation matrix: model vs brute force, on-axis bins of the three runs
    sel = []
    ticks = []
    for n, f, s in zip(names, facs, sl):
        on = np.zeros(f.nb, bool); on[:bl.NE] = True
        k = np.flatnonzero(MASK[s] & on) + s.start
        ticks.append((len(sel), n)); sel.extend(k)
    sel = np.array(sel)
    S_joint = np.cov(joint_s, rowvar=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, M, t in zip(axs, (corr(Cj + np.diag(noise))[np.ix_(sel, sel)], corr(S_joint)[np.ix_(sel, sel)]),
                        ("model: J J^T + quadratic beam moments", f"brute force: {N_TH} re-tracked (theta, nu) samples")):
        im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
        ax.set_title(t, fontsize=10)
        for pos, n in ticks:
            ax.axhline(pos - 0.5, color="k", lw=0.6); ax.axvline(pos - 0.5, color="k", lw=0.6)
        ax.set_xticks([p for p, _ in ticks]); ax.set_xticklabels([n for _, n in ticks], fontsize=8, ha="left")
        ax.set_yticks([p for p, _ in ticks]); ax.set_yticklabels([n for _, n in ticks], fontsize=8, va="top")
    fig.colorbar(im, ax=axs, shrink=0.8, label="correlation")
    fig.suptitle("On-axis flux correlations across runs and facilities (0.3-10 GeV)")
    fig.savefig(os.path.join(OUT, "joint_correlation.png"), dpi=130)
    plt.close(fig)

    # uncertainty breakdown, on-axis, per run
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, n, f, s in zip(axs, names, facs, sl):
        k = np.arange(bl.NE) + s.start
        mm_ = MASK[k]
        nom = A["nominal"][k]
        for p, sty in (("nu", "C1-"), ("theta", "C0-"), ("stat", "C2-"), ("interp", "C4:")):
            v = np.sqrt(np.diag(A["parts"][p])[k]) / nom
            ax.plot(ec, np.where(mm_ & (v > 0), v, np.nan), sty, label=p)   # zero -> gap on a log axis
        ax.plot(ec, np.where(mm_, np.sqrt(np.diag(A["C"])[k]) / nom, np.nan), "k-", lw=2, label="total")
        ax.plot(ec, np.where(mm_, np.abs(A["mean_shift"][k]) / nom, np.nan), "C3--", label="|theta mean shift|")
        _log_axis(ax); ax.set_yscale("log"); ax.set_title(f"{n} on-axis")
    axs[0].set_ylabel("fractional uncertainty"); axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "joint_breakdown.png"), dpi=130)
    plt.close(fig)
    say("\nfigures written to results/joint/")
except ImportError:
    say("matplotlib not available; skipping figures")

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(R, fh, indent=1)
with open(os.path.join(OUT, "log.txt"), "w") as fh:
    fh.write("\n".join(log) + "\n")
