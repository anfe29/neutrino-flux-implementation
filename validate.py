"""Validation suite for the factorised (kernel x hadron-yield) flux with
moment-morphed beam configurations.

Tests
  T1 separability       fold(kernel, n(h;nu)) == event-by-event flux, nominal and under NA61 throws
  T2 hold-out           morphed flux at off-grid configurations vs direct re-tracking,
                        compared with vertical interpolation, total-flux morphing, linear +-1 sigma
  T3 commutation        HP throws propagated through the morphed kernel vs direct, at hold-out points
  T4 coverage           NA61-only throws vs NA61 + uncovered parameters; pulls of pseudo-truth
  T5 positivity         Gaussian vs log-normal throws of the NA61 covariance
  T6 linearisation      eigenvector (Hessian) propagation vs 500 throws
  T7 PRISM              off-axis linear combination re-evaluated at hold-out configurations

Usage:  python -I validate.py [--fast]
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
from hpmorph import kernel as kn  # noqa: E402
from hpmorph import morph as mm  # noqa: E402
from hpmorph import target  # noqa: E402

FAST = "--fast" in sys.argv
N_PER_SPECIES = 80_000 if FAST else 600_000
N_COPIES = 2 if FAST else 4
N_THROWS_DIRECT = 20 if FAST else 50
N_THROWS = 200 if FAST else 500
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

GRID_AXES = [[0.97, 1.00, 1.03],          # horn current / nominal
             [-0.003, 0.0, 0.003],        # horn-1 x offset (m)
             [-0.030, 0.0, 0.030]]        # target z shift (m)
NOMINAL = bl.Config()

R = {}
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def mask_for(flux_nom):
    """Bins that matter: E in [0.3, 10] GeV and >1% of that detector's peak."""
    ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
    dens = flux_nom / np.diff(bl.E_EDGES)
    m = (ec >= 0.3) & (ec <= 10.0)
    return m[None, :] & (dens > 0.01 * dens.max(1, keepdims=True))


# ------------------------------------------------------------------ setup
t0 = time.time()
h = target.run_target_stage(N_PER_SPECIES)
udec = bl.make_copies(h, N_COPIES)
na = hp.make_na61()
model = hp.HPModel(na)
W0 = model.weights(h, model.nominal())
say(f"target stage: {h['n']} exit hadrons ({(h['treg'] >= 0).sum()} tertiaries), "
    f"{N_COPIES} decay copies, {time.time() - t0:.1f}s")
say(f"NA61 pseudo-data: {hp.NB} bins, {hp.NU} uncovered parameters")

grid = mm.Grid(GRID_AXES)
row, NR = kn.row_index(h, kn.COARSE)
n_nom = kn.hadron_yield(h, row, NR, W0)

t0 = time.time()
_built = [kn.build_kernel(h, bl.Config(*p), udec, row, NR, return_neff=True) for p in grid.points]
T_refs = np.stack([b[0] for b in _built])
NEFF = np.stack([b[1] for b in _built]).min(0)   # smallest effective entries over the references
t_kernel = (time.time() - t0) / len(grid.points)
F_refs = np.stack([bl.direct_flux(h, bl.Config(*p), udec, W0)[0] for p in grid.points])
inom = int(np.argmin(np.abs(grid.points - NOMINAL.vec()).sum(1)))
F_nom = F_refs[inom]
MASK = mask_for(F_nom)
say(f"grid: {len(grid.points)} configurations, kernel {NR} rows x {bl.NDET} positions x {bl.NE} bins, "
    f"{t_kernel:.2f}s per configuration")

# ------------------------------------------------------------- T1 separability
say("\nT1 separability at the nominal configuration: fold - direct, exactly, with its statistical error")
throws_d = [model.throw(np.random.default_rng(100 + t)) for t in range(N_THROWS_DIRECT)]
Wt = [model.weights(h, pt) for pt in throws_d]
D_nom, D_err = bl.direct_flux(h, NOMINAL, udec, W0)
T_nom0 = kn.build_kernel(h, NOMINAL, udec, row, NR)
sd_ref = np.stack([kn.fold(T_nom0, kn.hadron_yield(h, row, NR, w)) for w in Wt]).std(0)
variants = {
    "p, angle; mixed ancestry": (dict(kn.COARSE, z=np.array([-1.0, 5.0])), False),
    "p, angle, z; mixed ancestry": (kn.COARSE, False),
    "p, angle, z; split ancestry": (kn.COARSE, True),
    "2x finer p, angle; split": (kn.refine(kn.COARSE, 2), True),
    "4x finer p, angle; split": (kn.refine(kn.COARSE, 4), True),
}
R["T1"] = {}
mhp = MASK & (sd_ref > 0)
for name, (b, split) in variants.items():
    rw, nr = kn.row_index(h, b, split_ancestry=split)
    chi, bias = [], []
    for w in [W0] + Wt[:10]:
        res, err = kn.fold_residual(h, NOMINAL, udec, rw, nr, w)
        m = MASK & (err > 0)
        chi.append(np.mean((res / err)[m] ** 2))
        bias.append(np.sqrt(np.mean((res / sd_ref)[mhp] ** 2)))
    R["T1"][name] = dict(rows=nr, chi2_ndf=float(np.mean(chi)), rms_residual_in_hp_sigma=float(np.mean(bias)))
    say(f"  {name:30s} rows={nr:5d}  chi2/ndf={np.mean(chi):6.2f}   residual rms = {np.mean(bias):.3f} x HP sigma")
R["mc_stat_rel_median"] = float(np.median((D_err / D_nom)[MASK]))
say(f"  (median MC statistical error per flux bin: {R['mc_stat_rel_median']:.4f})")

# ---------------------------------------------------------------- T2 hold-out
say("\nT2 hold-out configurations (morph vs direct re-tracking)")
rng = np.random.default_rng(11)
lo = np.array([a[0] for a in GRID_AXES]); hi = np.array([a[-1] for a in GRID_AXES])
holdouts = lo + (hi - lo) * rng.random((6 if FAST else 12, 3))
holdouts = np.vstack([holdouts, [[1.03, 0.003, 0.03], [0.97, -0.003, 0.03],     # coupled corners
                                 [1.0, 0.0015, 0.0], [1.0, 0.0, -0.015]]])       # single-axis
axes_lin = []
for k in range(3):
    plus = minus = None
    for i, p in enumerate(grid.points):
        d = p - NOMINAL.vec()
        if np.count_nonzero(np.abs(d) > 1e-12) == 1 and abs(d[k]) > 0:
            if d[k] > 0:
                plus = i
            else:
                minus = i
    axes_lin.append((plus, minus, GRID_AXES[k][2] - GRID_AXES[k][1]))


def linear_pm(x):
    out = F_nom.copy()
    for k, (ip, im, delta) in enumerate(axes_lin):
        out += (F_refs[ip] - F_refs[im]) / 2 * (x[k] - NOMINAL.vec()[k]) / delta
    return out


# statistical error of each grid point's shift from nominal (common random numbers)
E_ref = np.stack([bl.direct_shift(h, bl.Config(*p), NOMINAL, udec, h["w0"] * W0)[1] for p in grid.points])

methods = ("kernel moment morph", "kernel vertical", "total-flux moment morph", "linear +-1 sigma",
           "kernel hybrid")
rows_out = []
morph_times = []
ho_truth = {}
for x in holdouts:
    cfg = bl.Config(*x)
    dsh, esh = bl.direct_shift(h, cfg, NOMINAL, udec, h["w0"] * W0)
    truth = F_nom + dsh
    ho_truth[tuple(x)] = truth
    c = grid.coeffs(x)
    t0 = time.time()
    Tm = mm.morph_kernel(T_refs, c, bl.U_EDGES, "moment")
    morph_times.append(time.time() - t0)
    pred = {
        methods[0]: kn.fold(Tm, n_nom),
        methods[1]: kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "vertical"), n_nom),
        methods[2]: np.clip(mm.moment_morph(F_refs, c, bl.U_EDGES)[0], 0, None),
        methods[3]: linear_pm(x),
        methods[4]: kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "hybrid", neff=NEFF), n_nom),
    }
    shift = truth - F_nom
    var_interp = np.tensordot(c ** 2, E_ref ** 2, axes=(0, 0))
    var_lin = sum(((x[k] - NOMINAL.vec()[k]) / (2 * dl)) ** 2 * (E_ref[ip] ** 2 + E_ref[im] ** 2)
                  for k, (ip, im, dl) in enumerate(axes_lin))
    var_pred = {methods[0]: var_interp, methods[1]: var_interp, methods[2]: var_interp, methods[3]: var_lin,
                methods[4]: var_interp}
    rec = dict(I=x[0], hx_mm=1e3 * x[1], dz_mm=1e3 * x[2],
               shift_rel_rms=float(np.sqrt(np.mean((shift / truth)[MASK] ** 2))))
    for mname, p in pred.items():
        res = p - truth
        rec[mname] = dict(
            unexplained=float(np.abs(res)[MASK].sum() / np.abs(shift)[MASK].sum()),
            rel_rms=float(np.sqrt(np.mean((res / truth)[MASK] ** 2))),
            rel_max=float(np.max(np.abs(res / truth)[MASK])),
            chi2_ndf=float(np.mean((res ** 2 / (esh ** 2 + var_pred[mname]))[MASK & (esh > 0)])),
        )
    rows_out.append(rec)
R["T2"] = rows_out
say(f"  morph + fold time per configuration: {np.mean(morph_times):.2f}s")
say("  config (I, hx mm, dz mm)  shift rms | residual rel rms (chi2/ndf) per method: " + " | ".join(methods))
for r in rows_out:
    say(f"  ({r['I']:.3f}, {r['hx_mm']:+.1f}, {r['dz_mm']:+.1f})   {r['shift_rel_rms']:.4f} | "
        + " | ".join(f"{r[m]['rel_rms']:.4f} ({r[m]['chi2_ndf']:.2f})" for m in methods))
summary = {m: dict(median_rel_rms=float(np.median([r[m]['rel_rms'] for r in rows_out])),
                   max_rel_rms=float(np.max([r[m]['rel_rms'] for r in rows_out])),
                   median_unexplained=float(np.median([r[m]['unexplained'] for r in rows_out])),
                   median_chi2_ndf=float(np.median([r[m]['chi2_ndf'] for r in rows_out])),
                   max_chi2_ndf=float(np.max([r[m]['chi2_ndf'] for r in rows_out])))
           for m in methods}
R["T2_summary"] = summary
for m in methods:
    s = summary[m]
    say(f"  {m:24s} median rel rms={s['median_rel_rms']:.4f}  worst={s['max_rel_rms']:.4f}  "
        f"unexplained={s['median_unexplained']:.3f}  chi2/ndf median={s['median_chi2_ndf']:.2f} worst={s['max_chi2_ndf']:.2f}")


# ------------------------------------------------- T2b wide horn-current scan
say("\nT2b wide horn-current scan (grid I = 0.80, 1.00, 1.20; others nominal)")
wide = mm.Grid([[0.80, 1.00, 1.20], [0.0], [0.0]])
_bw = [kn.build_kernel(h, bl.Config(*p), udec, row, NR, return_neff=True) for p in wide.points]
Tw = np.stack([b[0] for b in _bw]); NEFFw = np.stack([b[1] for b in _bw]).min(0)
Fw = np.stack([bl.direct_flux(h, bl.Config(*p), udec, W0)[0] for p in wide.points])
Ew = np.stack([bl.direct_shift(h, bl.Config(*p), NOMINAL, udec, h["w0"] * W0)[1] for p in wide.points])
R["T2b"] = []
for I in (0.85, 0.90, 1.10, 1.15):
    x = np.array([I, 0.0, 0.0])
    dsh, esh = bl.direct_shift(h, bl.Config(*x), NOMINAL, udec, h["w0"] * W0)
    truth = F_nom + dsh
    c = wide.coeffs(x)
    lin = F_nom + (Fw[2] - Fw[0]) / 2 * (I - 1.0) / 0.2
    preds = {methods[0]: kn.fold(mm.morph_kernel(Tw, c, bl.U_EDGES, "moment"), n_nom),
             methods[1]: kn.fold(mm.morph_kernel(Tw, c, bl.U_EDGES, "vertical"), n_nom),
             methods[2]: np.clip(mm.moment_morph(Fw, c, bl.U_EDGES)[0], 0, None),
             methods[3]: lin,
             methods[4]: kn.fold(mm.morph_kernel(Tw, c, bl.U_EDGES, "hybrid", neff=NEFFw), n_nom)}
    vint = np.tensordot(c ** 2, Ew ** 2, axes=(0, 0))
    vlin = ((I - 1.0) / 0.4) ** 2 * (Ew[0] ** 2 + Ew[2] ** 2)
    rec = dict(I=I, shift_rel_rms=float(np.sqrt(np.mean(((truth - F_nom) / truth)[MASK] ** 2))))
    for mname, p in preds.items():
        res = p - truth
        v = vlin if mname == methods[3] else vint
        rec[mname] = dict(rel_rms=float(np.sqrt(np.mean((res / truth)[MASK] ** 2))),
                          chi2_ndf=float(np.mean((res ** 2 / (esh ** 2 + v))[MASK & (esh > 0)])))
    R["T2b"].append(rec)
    say(f"  I={I:.2f}  shift {rec['shift_rel_rms']:.3f} | " + " | ".join(
        f"{m}: {rec[m]['rel_rms']:.4f} ({rec[m]['chi2_ndf']:.2f})" for m in methods))

# --------------------------------------------------------------- T3 commutation
say("\nT3 HP throws through the morphed kernel vs direct, at hold-out configurations")
R["T3"] = []
for x in holdouts[-6:-4]:
    cfg = bl.Config(*x)
    Tm = mm.morph_kernel(T_refs, grid.coeffs(x), bl.U_EDGES, "moment")
    pred0 = kn.fold(Tm, n_nom)
    dd = np.stack([bl.direct_flux(h, cfg, udec, w)[0] for w in Wt]) - bl.direct_flux(h, cfg, udec, W0)[0]
    dp = np.stack([kn.fold(Tm, kn.hadron_yield(h, row, NR, w)) for w in Wt]) - pred0
    sd = dd.std(0)
    m = MASK & (sd > 0)
    err = float(np.sqrt(np.mean(((dp - dd) / sd)[:, m] ** 2)))
    ratio = (dp.std(0) / sd)[m]
    R["T3"].append(dict(config=x.tolist(), hp_shift_error_in_sigma=err,
                        sd_ratio_median=float(np.median(ratio)),
                        sd_ratio_min=float(ratio.min()), sd_ratio_max=float(ratio.max())))
    say(f"  ({x[0]:.3f}, {1e3 * x[1]:+.1f} mm, {1e3 * x[2]:+.1f} mm): throw-shift error rms {err:.3f} sigma, "
        f"sd(morph)/sd(direct) median {np.median(ratio):.3f} [{ratio.min():.3f}, {ratio.max():.3f}]")

# --------------------------------------------------------- T4 coverage + T6 lin.
say("\nT4 coverage: NA61-only vs NA61 + uncovered parameters (nominal configuration)")
T_nom = T_refs[inom]
R["T3_reference_separability_sigma"] = R["T1"]["p, angle, z; split ancestry"]["rms_residual_in_hp_sigma"]
f0 = kn.fold(T_nom, n_nom)


def fold_point(pt):
    return kn.fold(T_nom, kn.hadron_yield(h, row, NR, model.weights(h, pt)))


thr_rng = np.random.default_rng(500)
full = np.stack([fold_point(model.throw(thr_rng)) for _ in range(N_THROWS)])
na_only = np.stack([fold_point(model.throw(thr_rng, uncovered=False)) for _ in range(N_THROWS)])
sd_full, sd_na = full.std(0), na_only.std(0)
f_truth = kn.fold(T_nom, kn.hadron_yield(h, row, NR, hp.truth_weights(h)))
R["T4"] = {}
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
for d in range(bl.NDET):
    m = MASK[d]
    kpk = np.argmax(f0[d] / np.diff(bl.E_EDGES))
    pull_na = (f_truth[d] - f0[d])[m] / sd_na[d][m]
    pull_full = (f_truth[d] - f0[d])[m] / sd_full[d][m]
    R["T4"][f"{bl.DET_X[d]:.0f} m"] = dict(
        peak_E=float(ec[kpk]), frac_sd_na61_only_peak=float(sd_na[d, kpk] / f0[d, kpk]),
        frac_sd_full_peak=float(sd_full[d, kpk] / f0[d, kpk]),
        rms_pull_na61_only=float(np.sqrt(np.mean(pull_na ** 2))),
        rms_pull_full=float(np.sqrt(np.mean(pull_full ** 2))))
    r = R["T4"][f"{bl.DET_X[d]:.0f} m"]
    say(f"  {bl.DET_X[d]:4.0f} m  peak {ec[kpk]:.2f} GeV: sd/flux NA61-only {r['frac_sd_na61_only_peak']:.3f}, "
        f"full {r['frac_sd_full_peak']:.3f};  rms pull of pseudo-truth: NA61-only {r['rms_pull_na61_only']:.2f}, "
        f"full {r['rms_pull_full']:.2f}")

say("\nT5 positivity of Gaussian throws")
pos_rng = np.random.default_rng(5)
neg_any, neg_frac = [], []
for _ in range(2000):
    d, _ = model.throw(pos_rng, "gauss", uncovered=False)
    neg_any.append((d < 0).any()); neg_frac.append((d < 0).mean())
logn = np.stack([fold_point(model.throw(thr_rng, "lognormal", uncovered=False)) for _ in range(N_THROWS)])
ratio_ln = (logn.std(0) / sd_na)[MASK]
R["T5"] = dict(frac_throws_with_negative_bin=float(np.mean(neg_any)),
               mean_frac_negative_bins=float(np.mean(neg_frac)),
               lognormal_vs_gauss_sd_ratio_median=float(np.median(ratio_ln)),
               lognormal_mean_shift_rel_median=float(np.median(((logn.mean(0) - f0) / f0)[MASK])))
say(f"  Gaussian: {100 * R['T5']['frac_throws_with_negative_bin']:.1f}% of throws have >=1 negative NA61 bin "
    f"({100 * R['T5']['mean_frac_negative_bins']:.2f}% of bins on average)")
say(f"  log-normal: flux sd / Gaussian sd median {R['T5']['lognormal_vs_gauss_sd_ratio_median']:.3f}")

say("\nT6 eigenvector (Hessian) propagation vs throws")
dv = np.stack([fold_point(model.eigen_shift(k)) - f0 for k in range(hp.NB)])
du = np.stack([fold_point(model.uncov_shift(k)) - f0 for k in range(hp.NU)])
sd_lin_na = np.sqrt((dv ** 2).sum(0))
sd_lin = np.sqrt((dv ** 2).sum(0) + (du ** 2).sum(0))
r_na = (sd_lin_na / sd_na)[MASK]
r_full = (sd_lin / sd_full)[MASK]
contrib = np.sort((dv[:, MASK] ** 2).sum(1))[::-1]
n99 = int(np.searchsorted(np.cumsum(contrib) / contrib.sum(), 0.99) + 1)
R["T6"] = dict(sd_ratio_na61_median=float(np.median(r_na)), sd_ratio_na61_range=[float(r_na.min()), float(r_na.max())],
               sd_ratio_full_median=float(np.median(r_full)), sd_ratio_full_range=[float(r_full.min()), float(r_full.max())],
               eigenvectors_for_99pct=n99)
say(f"  NA61 block: sd(linear)/sd(throws) median {np.median(r_na):.3f} [{r_na.min():.3f}, {r_na.max():.3f}]")
say(f"  full:       sd(linear)/sd(throws) median {np.median(r_full):.3f} [{r_full.min():.3f}, {r_full.max():.3f}]")
say(f"  {n99} of {hp.NB} NA61 eigenvectors carry 99% of the flux variance (ordered by flux impact)")
say(f"  (throw-sampling precision on an sd with {N_THROWS} throws: ~{1 / np.sqrt(2 * N_THROWS):.3f})")

# ------------------------------------------------------------------- T7 PRISM
say("\nT7 DUNE-PRISM-style linear combination at hold-out configurations")
dens_nom = F_nom / np.diff(bl.E_EDGES)
fit = (ec > 0.5) & (ec < 3.0)
target_shape = np.exp(-0.5 * ((ec - 1.2) / 0.25) ** 2)
A = dens_nom[:, fit].T
scale = target_shape[fit].max() / dens_nom[0].max()
lam = 1e-3 * np.trace(A.T @ A) / A.shape[1]
coef = np.linalg.solve(A.T @ A + lam * np.eye(bl.NDET), A.T @ target_shape[fit])
comb_nom = coef @ dens_nom
R["T7"] = []
for x in np.vstack([holdouts[:4], holdouts[-2:]]):
    c = grid.coeffs(x)
    Tm = mm.morph_kernel(T_refs, c, bl.U_EDGES, "hybrid", neff=NEFF)
    pred = coef @ (kn.fold(Tm, n_nom) / np.diff(bl.E_EDGES))
    true = coef @ (ho_truth[tuple(x)] / np.diff(bl.E_EDGES))
    lin = coef @ (linear_pm(x) / np.diff(bl.E_EDGES))
    nrm = np.abs(target_shape[fit]).max()
    rec = dict(config=x.tolist(),
               shift_rms=float(np.sqrt(np.mean(((true - comb_nom)[fit] / nrm) ** 2))),
               morph_resid_rms=float(np.sqrt(np.mean(((pred - true)[fit] / nrm) ** 2))),
               linear_resid_rms=float(np.sqrt(np.mean(((lin - true)[fit] / nrm) ** 2))))
    R["T7"].append(rec)
    say(f"  ({x[0]:.3f}, {1e3 * x[1]:+.1f}, {1e3 * x[2]:+.1f}): change of combined flux {rec['shift_rms']:.4f}, "
        f"morph residual {rec['morph_resid_rms']:.4f}, linear residual {rec['linear_resid_rms']:.4f} (fraction of target peak)")
say(f"  PRISM coefficients (0..30 m): {np.array2string(coef, precision=3)}")

# ------------------------------------------------------------------- figures
try:
    import figures

    x = np.array([1.0, 0.0015, 0.0])
    c = grid.coeffs(x)
    preds = {
        "kernel hybrid morph": kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "hybrid", neff=NEFF), n_nom),
        "kernel vertical": kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "vertical"), n_nom),
        "total-flux moment morph": np.clip(mm.moment_morph(F_refs, c, bl.U_EDGES)[0], 0, None),
        "linear ±1σ": linear_pm(x),
    }
    figures.holdout_plot(F_nom, ho_truth[tuple(x)], preds, MASK, x, os.path.join(OUT, "holdout_ratio.png"))
    figures.coverage_plot(f0, sd_na, sd_full, f_truth, MASK, os.path.join(OUT, "hp_coverage.png"))
    say("\nfigures written to results/")
except ImportError:
    say("matplotlib not available; skipping figures")

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
with open(os.path.join(OUT, "log.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
