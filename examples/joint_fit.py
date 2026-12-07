"""Consumer side: a joint analysis that uses ONLY the published releases.

Scenario: a NuMI-like near detector measures its flux (on-axis and 14.6 mrad off-axis).
Because both facilities use the same hadron-production database, that measurement
constrains the SHARED nu parameters, and the constraint carries over to the LBNF-like
runs through their own Jacobians.  The beam parameters of the NuMI-like facility are
fitted alongside; the LBNF-like beam parameters are untouched (not shared).

Steps
  1. load releases, check they share a database, assemble the prior model
  2. make pseudo-data: "nature" hadron production (a different model) at a true NuMI beam
     configuration offset from nominal, re-tracked event by event, plus measurement errors
  3. linear-Gaussian update of (nu, theta_NuMI) with the NuMI data
  4. predict the LBNF-like runs: posterior mean and covariance
  5. check against the LBNF-like pseudo-truth; compare with what you get if the
     cross-facility correlation is ignored, and if the data are counted twice

Run after joint_validate.py:  python -I examples/joint_fit.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np  # noqa: E402

np.seterr(all="ignore")

from hpmorph import beamline as bl  # noqa: E402
from hpmorph import hadprod as hp  # noqa: E402
from hpmorph import kernel as kn  # noqa: E402
from hpmorph import release as rl  # noqa: E402
from hpmorph import target  # noqa: E402

RES = os.path.join(HERE, "..", "results", "joint")
rels = [rl.load(os.path.join(RES, f"release_{f}.npz")) for f in ("LBNF-like", "NuMI-like")]
A = rl.assemble(rels)                                   # step 1 (raises if databases differ)
n_nu = len(A["nu_ids"])
print(f"database {rels[0]['database']}, {n_nu} shared nu parameters, joint vector {A['C'].shape[0]} bins")

# where each run sits in the joint vector
idx = {}
s0 = 0
for rel in rels:
    R, nb = rel["nominal"].shape
    for a, name in enumerate(rel["run_names"]):
        idx[name] = slice(s0 + a * nb, s0 + (a + 1) * nb)
    s0 += R * nb
L = np.r_[idx["LBNF 293 kA"], idx["LBNF 280 kA"]]
N = np.r_[idx["NuMI ME"]]
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])


def analysis_mask(sel, ndet):
    nom = A["nominal"][sel].reshape(-1, ndet, bl.NE) / np.diff(bl.E_EDGES)
    m = ((ec >= 0.3) & (ec <= 10))[None, None, :] & (nom > 0.01 * nom.max(2, keepdims=True))
    return m.ravel()


mL = analysis_mask(L, bl.LBNF_LIKE.ndet)
mN = analysis_mask(N, bl.NUMI_LIKE.ndet)

# ---------------------------------------------------------------- 2. pseudo-data
# same seeds and sizes as joint_validate.py (full or --fast, read from the release)
full = rels[0]["mc"]["exit_hadrons"] > 200_000
N1, N2, COPIES = (200_000, 150_000, 4) if full else (60_000, 50_000, 2)
model = hp.HPModel(hp.make_na61())
h1 = target.run_target_stage(N1, seed=1, length=0.95); u1 = bl.make_copies(h1, COPIES, seed=7)
h2 = target.run_target_stage(N2, seed=21, length=1.2); u2 = bl.make_copies(h2, COPIES, seed=9)
assert h1["n"] == rels[0]["mc"]["exit_hadrons"] and h2["n"] == rels[1]["mc"]["exit_hadrons"]
nat1, nat2 = hp.truth_weights(h1), hp.truth_weights(h2)
true_theta = {"NuMI ME": np.array([1.004, 0.0008, -0.004]),          # true configurations, inside the priors
              "LBNF 293 kA": np.array([0.997, -0.0006, 0.003]),
              "LBNF 280 kA": np.array([0.952, -0.0008, 0.004])}


def nature(h, u, geo, w, theta):
    c = bl.transport_cache(h, bl.Config(*theta), u, geo)
    return kn.direct_from_cache(c, h, h["w0"] * w).ravel()


y_true = nature(h2, u2, bl.NUMI_LIKE, nat2, true_theta["NuMI ME"])
L_true = np.concatenate([nature(h1, u1, bl.LBNF_LIKE, nat1, true_theta[r]) for r in ("LBNF 293 kA", "LBNF 280 kA")])

# measurement: 3% uncorrelated per bin + 4% normalisation, one realisation
rng = np.random.default_rng(77)
C_meas = np.diag((0.03 * y_true) ** 2) + np.outer(0.04 * y_true, 0.04 * y_true)
y = y_true + np.linalg.cholesky(C_meas + 1e-30 * np.eye(len(y_true))) @ rng.standard_normal(len(y_true))

# ------------------------------------------------------------- 3. the update
relN = rels[1]
J_N = A["J_nu"][N]                                       # (nN, n_nu)  shared columns
B_N = relN["b"][0]                                       # (nN, 3)     NuMI beam parameters
S_th = np.diag(relN["sigma_common"] ** 2 + relN["sigma_run"] ** 2)
mu_N = A["mu"][N]
noise_N = A["parts"]["stat"][np.ix_(N, N)] + A["parts"]["interp"][np.ix_(N, N)] + C_meas
G = np.hstack([J_N, B_N])                                # response to x = (nu, theta_NuMI)
P0 = np.zeros((n_nu + 3, n_nu + 3)); P0[:n_nu, :n_nu] = np.eye(n_nu); P0[n_nu:, n_nu:] = S_th
mN_idx = np.flatnonzero(mN)
Gm, rm, Nm = G[mN_idx], (y - mu_N)[mN_idx], noise_N[np.ix_(mN_idx, mN_idx)]
Sinv = np.linalg.inv(Gm @ P0 @ Gm.T + Nm)
K = P0 @ Gm.T @ Sinv
x_post = K @ rm
P_post = P0 - K @ Gm @ P0
nu_post, Cnu_post = x_post[:n_nu], P_post[:n_nu, :n_nu]
th_post = x_post[n_nu:]
print(f"\nNuMI-like fit: fitted beam offsets (I, hx mm, dz mm) = ({th_post[0]:+.4f}, {1e3 * th_post[1]:+.2f}, "
      f"{1e3 * th_post[2]:+.2f}); true ({true_theta['NuMI ME'][0] - 1:+.4f}, {1e3 * true_theta['NuMI ME'][1]:+.2f}, "
      f"{1e3 * true_theta['NuMI ME'][2]:+.2f}); prior sd ({np.sqrt(S_th[0, 0]):.4f}, {1e3 * np.sqrt(S_th[1, 1]):.2f}, "
      f"{1e3 * np.sqrt(S_th[2, 2]):.2f})")
u_names = [i for i in A["nu_ids"] if i.startswith("uncov")]
u_idx = [A["nu_ids"].index(i) for i in u_names]
print("uncovered parameters (prior 0 +- 1):")
for i, n in zip(u_idx, u_names):
    print(f"  {n:28s} {nu_post[i]:+.2f} +- {np.sqrt(Cnu_post[i, i]):.2f}")

# ------------------------------------------------------------- 4. LBNF prediction
J_L = A["J_nu"][L]
others_L = (A["parts"]["theta"] + A["parts"]["stat"] + A["parts"]["interp"])[np.ix_(L, L)]
nostat_L = (A["parts"]["theta"] + A["parts"]["interp"])[np.ix_(L, L)]
mu_prior = A["mu"][L]
C_prior = J_L @ J_L.T + others_L
mu_post = mu_prior + J_L @ nu_post
C_post = J_L @ Cnu_post @ J_L.T + others_L


def chi2(res, C, m, frac=0.995):
    """chi2 of res in the leading eigenmodes of C carrying `frac` of its variance.

    The pseudo-truth is made from the same simulated hadrons as the model, so the
    MC-statistical term is left out of C here (it would make every check look good)."""
    i = np.flatnonzero(m)
    w, V = np.linalg.eigh(C[np.ix_(i, i)])
    o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), frac) + 1)
    z = V[:, :k].T @ res[i] / np.sqrt(w[:k])
    return float((z ** 2).sum()), k


print("\nLBNF-like prediction vs its pseudo-truth (analysis bins)")
for label, mu, C, Cn in (("prior (no NuMI data)", mu_prior, C_prior, J_L @ J_L.T + nostat_L),
                         ("posterior (NuMI data, shared nu)", mu_post, C_post, J_L @ Cnu_post @ J_L.T + nostat_L)):
    c2, k = chi2(L_true - mu, Cn, mL)
    sd = np.sqrt(np.diag(C))
    pk = [int(np.argmax(mu[s].reshape(-1, bl.NE)[0] / np.diff(bl.E_EDGES))) for s in (slice(0, 420), slice(420, 840))]
    print(f"  {label:34s} on-axis peak sd: 293 kA {sd[pk[0]] / mu[pk[0]]:.3f}, 280 kA {sd[420 + pk[1]] / mu[420 + pk[1]]:.3f};"
          f"  chi2 of truth = {c2:.1f} for {k} modes")

# ------------------------------------------------------------- 5. what goes wrong otherwise
# (a) ignore the cross-facility correlation: the NuMI fit tunes "its own" copy of nu
print("\nIf the cross-facility correlation is ignored, the LBNF-like prediction stays at the prior:")
print("  no reduction of uncertainty, and the information in the NuMI data is lost.")
# (b) double counting: apply the NuMI constraint, then fit again with the SAME data and the posterior as prior
Sinv2 = np.linalg.inv(Gm @ P_post @ Gm.T + Nm)
K2 = P_post @ Gm.T @ Sinv2
x2 = x_post + K2 @ (rm - Gm @ x_post)
P2 = P_post - K2 @ Gm @ P_post
C_dbl = J_L @ P2[:n_nu, :n_nu] @ J_L.T + others_L
mu_dbl = mu_prior + J_L @ x2[:n_nu]
c2d, kd = chi2(L_true - mu_dbl, J_L @ P2[:n_nu, :n_nu] @ J_L.T + nostat_L, mL)
pk0 = int(np.argmax(mu_dbl[:420].reshape(-1, bl.NE)[0] / np.diff(bl.E_EDGES)))
print(f"  counting the NuMI data twice: on-axis peak sd 293 kA {np.sqrt(C_dbl[pk0, pk0]) / mu_dbl[pk0]:.3f}; "
      f"chi2 of truth = {c2d:.1f} for {kd} modes")
