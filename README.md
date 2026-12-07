# hpmorph: toy test bench for hadron-production-anchored flux interpolation

Flux at a detector is written as a transport kernel (depends only on the beam
configuration theta) folded with a target-exit hadron distribution (depends
only on hadron-production nuisances nu, anchored to NA61-like data):

    Phi(E; x, theta, nu) = sum_h T_theta(E, x | h) * n(h; nu)

The kernel is interpolated over a grid of beam configurations (bin-by-bin,
moment morphing, or a hybrid); NA61 throws and eigenvectors enter only as
weights on stored target-stage hadrons, so they never require re-tracking.

This is a toy (thin-lens horns, one generation of reinteraction, no muon
decays). It shows the method's mechanics and failure modes, not LBNF numbers.

## Layout

| File | Role |
|---|---|
| `hpmorph/hadprod.py` | xF-pT models, NA61-like pseudo-data and covariance, nuisance model, weight function |
| `hpmorph/target.py` | target stage, run once; exit hadrons with ancestry |
| `hpmorph/beamline.py` | horns, decay pipe, 7 off-axis positions; `direct_flux`, `direct_shift` |
| `hpmorph/kernel.py` | kernel rows, build, fold, exact separability residual |
| `hpmorph/morph.py` | tensor-grid coefficients, moment / vertical / hybrid morphing |
| `validate.py` | tests T1-T7 -> `results/` |
| `figures.py` | the two figures (also called by `validate.py`) |
| `experiments/` | diagnostics: morphing variants and node density, clipping, high-E separability |

## Running

Requires numpy (and matplotlib for figures).

    python -I validate.py --fast      # ~1 min
    python -I validate.py             # ~15 min, the numbers in results/log.txt
    python -I experiments/morph_variants.py 300000

## Main results (full run, see results/log.txt)

* Separability: chi2/ndf of fold - direct 36.9 (coarse) -> 2.9 (4x finer rows); bias sits at high E.
* Within tolerances, bin-by-bin kernel interpolation is best (median chi2/ndf 0.96);
  moment morphing 2.3, linear +-1 sigma fails at coupled corners.
* Horn current +-20%: three nodes fail for every method; five nodes pass.
* NA61 throws through a morphed kernel match direct re-tracking to 0.07 sigma.
* NA61-only throws: ~3% at the peak; with uncovered parameters 13-16%, and only then do pulls cover.
* 10 of 98 NA61 eigenvectors carry 99% of the flux variance.

## Joint error model (multi-run, multi-facility)

| File | Role |
|---|---|
| `hpmorph/joint.py` | shared nu basis with stable IDs; `Facility` (kernels, Jacobians, b/H, interpolation variance, bootstrap); `theta_moments` |
| `hpmorph/release.py` | release save/load; `assemble` (joint mean and covariance; refuses mixed databases; beam priors overridable) |
| `joint_validate.py` | builds an LBNF-like (293 / 280 kA) and a NuMI-like facility, writes releases, runs checks V1-V5 -> `results/joint/` |
| `examples/joint_fit.py` | consumer: NuMI-like ND pseudo-data constrains shared nu, prediction for LBNF-like runs |
| `plot_release.py` | uncertainty breakdown from release files only |

    python -I joint_validate.py          # ~10 min (--fast: ~30 s)
    python -I examples/joint_fit.py      # needs the releases from joint_validate.py

Rule: carry every uncertainty as a response to named parameters (J_nu, b, H) plus a
bootstrap; assemble covariances only in the analysis. Never interpolate covariance
matrices (V5: the interpolated matrix has negative eigenvalues).

Main results (results/joint/log.txt):
* nu block vs 400 event-by-event throws shared by both facilities: sd ratio 0.985;
  correlation error 0.036-0.040 rms (sampling noise 0.026-0.029); cross-facility mean |rho| 0.72.
* joint (nu + theta) vs 150 re-tracked samples: chi2/K = 0.90 in the leading modes.
* bootstrap errors cover an independent sample (pull rms 0.93); per-bin sum(w^2) is 31% too small.
* NuMI-like ND data cut the LBNF-like on-axis peak uncertainty from 12.5% to 3.4%, and the
  pseudo-truth stays covered (chi2 9.1 for 12 modes).

## Shared-field framework (beams + atmospheric, high-statistics ready)

One hadron-production field shared by every flux; each flux contributes only its footprint
(exact ancestry) and its own local parameters. Built for joint fits at DUNE / Hyper-K statistics.

| File | Role |
|---|---|
| `hpmorph/field.py` | universal grid (channel x x x pT x ln E x nucleus) + absorption; ancestry matrices (ln W linear in the field); Gaussian-process prior; hyperparameter fit (type-II ML) on thin-target data; toy "nature" with scaling and A-dependence violations |
| `hpmorph/atmos.py` | toy atmospheric cascade with full ancestry (pi/K decay vs re-interaction, tertiaries, muon decay; 2 flavours x 2 zenith angles) |
| `hpmorph/flux_models.py` | `BeamFlux`, `AtmosFlux`: exact evaluation by re-weighting, Jacobians (footprints), local responses; exact MC covariance (G diag(w^2) G^T per independent unit); MC variance of the beam-configuration response |
| `hpmorph/globalfit.py` | Gauss-Newton in whitened parameters with exact re-evaluation; MC statistics, discrepancy terms and explicit normalisation nuisances in the likelihood; predictions; leave-one-out tension checks |
| `hpstress.py` | stage tests S1-S7 -> `results/global/` |
| `experiments/closure_debug.py`, `inadequacy_debug.py`, `theta_response_debug.py`, `fd_bias_debug.py` | the diagnostics that found and fixed the failure modes below |

    python -I hpstress.py --fast     # ~3 min
    python -I hpstress.py            # full statistics

### Failure modes found by the stress test (and fixed)

1. **Linearised (fixed-covariance) analysis**: biased at every exposure, catastrophically at high statistics.
   Fix: exact re-evaluation (Gauss-Newton on re-weighted fluxes).
2. **Bootstrap MC covariance with too few replicas** is rank-deficient (rank 118 of 211 bins with 2 x 60
   replicas); at 1e8 events the fit treats the missing directions as exact and chases MC noise.
   Fix: exact covariance G diag(w^2) G^T over independent simulation units.
3. **MC noise of the beam-configuration response** (node shifts) looks like signal at high statistics.
   Fix: its variance in the likelihood, as a fixed prior expectation.
4. **Parameter-dependent covariance without its log-determinant** rewards the fit for moving to where its
   errors are larger. Fix: covariances fixed during the fit.
5. **Peelle's puzzle**: a normalisation uncertainty written as a covariance built from measured values
   makes a least-squares fit scale the model down (-6% with MC covariance, -56% without).
   Fix: normalisations as explicit multiplicative nuisance parameters.

### Main results (results/global/log.txt, full statistics)

* Exact / robust treatments: every target pull <= 0.7 from 1e4 to 1e8 events per near-detector dataset;
  25 pseudo-experiments: far-detector 1-5 GeV within 1 sd in 64% / 72% (1e5 / 1e8), pull rms 0.9;
  5 independent truth samples: mean pulls -0.16 to -0.29.
* Linearised (fixed-covariance) treatment: far/near pull -11.5 at 1e8; 0% coverage.
* Precision plateaus near 1e5 events: normalisation, MC statistics and the prior dominate beyond that.
* Beam-atmospheric prior correlation is set by the unconstrained carbon-air correlation length (0.15-0.88).
* A 10% NuMI-like distortion is only weakly flagged by leave-one-out checks, but does not bias the far detector.

## Flux first for PRISM: cross-section safety and many beam parameters

| File | Role |
|---|---|
| `hpmorph/globalfit.py` | + shared cross-section block (`Dataset.xsec_group/xsec_basis`: rates = flux x exp(B a), same at every position), `lincomb` targets (PRISM residual), `fit_multistart` |
| `hpmorph/flux_models.py` | + `Rebinned` (coarse-binned flux view, e.g. a nu-e standard candle) |
| `hpmorph/beamconfig.py` | 9-parameter beam configuration; general transport; quadratic SnowStorm over decay copies with nominal control variate and exact noise; +-1 sigma comparators; energy smoothing; `ResponseFlux` |
| `degeneracy_test.py` | flux-only vs + sigma(E) block vs + standard candle, on rate data with a cross-section distortion |
| `snowstorm_test.py` | response accuracy vs re-tracking; global fit with 9 beam parameters (closure and nature); coverage |
| `experiments/snowstorm_smooth.py` | the diagnostic behind energy smoothing |

Main results (results/degeneracy/, results/snowstorm/):
* Flux-only fit on rate data at 1e8: far-detector pull -10.8, PRISM residual chi2 157/26, 0% coverage.
  With the sigma(E) block: pull -0.59, PRISM chi2 29/26, 73% coverage; cost ~0.4% absolute FD precision.
* Response accuracy at joint 2 sigma (chi2/obs, ND): +-1 sigma linear 4.7, SnowStorm linear 7.7,
  SnowStorm quadratic 0.80, smoothed 0.45. Linear estimators fail once parameters move together.
* Raw responses give spurious beam-parameter constraints (chi2 23-48 / 9); energy smoothing fixes (6-17 / 9).
* Vertical offsets are sign-degenerate (detectors displaced only in x): use profile scans, not Laplace errors.

## Run-plan scan (unoscillated flux)

`runplan_scan.py` (+ `plot_runplan.py`): 16 candidate near-detector positions (0-30 m), flat POT split over N
of them, exposures 1e6 / 1e8 (events if all POT were on-axis); rate data with a position-independent
cross-section distortion; most robust flux model (field + smoothed quadratic SnowStorm, 9 beam parameters).
Results in results/runplan/:
* flux-only fits break at 1e8 once N >= 3 (FD pull -1.75 to -3.3) and get worse with more positions;
* with the sigma(E) block the far-detector flux is unbiased for every N (pulls <= 0.6, coverage 70-80%);
* sigma(E)/flux separation saturates at ~6 positions (shape error 4.2% on-axis only -> 1.4%);
* with sigma(E) free, the near detector keeps 86-98% of the thin-target-only far-detector flux uncertainty:
  the absolute far-detector flux rests on hadron-production data;
* at 1e6, PRISM coefficient noise exceeds the flux mismatch beyond ~6 positions (flat plan);
* beam-parameter inference degrades at >= 11 positions and 1e8.
