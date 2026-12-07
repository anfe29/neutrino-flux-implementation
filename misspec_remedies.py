"""Remedies for hadron-production misspecification, and coverage at the edge of the silent region.

Uses the model, nature and misspecification catalogue of hpmisspec.py.  Evaluated on the cases the scan
found damaging (A: dataset normalisation; B: local shape), 1e8, variant XC, N = 4 and 16.

Remedies:
  R0  none (baseline)
  R1  PDG-style scale factor per thin-target dataset from its leave-one-out chi2:  C_k -> s_k^2 C_k,
      s_k^2 = max(1, chi2_k / n_k)  (Asimov: chi2_k -> n_k + lambda_k)
  R2  hierarchical error model: per dataset an extra normalisation variance tau_k^2 and an error scale s_k,
      fitted by type-II maximum likelihood on the thin-target data together with the field prior
      (half-normal penalty: tau ~ 2 x quoted normalisation, ln s ~ N(0, 0.5))
  R3  drop any dataset whose leave-one-out z (projected) exceeds 3, refit
  R4  conservative: every quoted normalisation error doubled, no data-driven step
  R5  better in-situ candle: nu-e normalisation 1% (from 3%) and bin errors 2% (from 4%)
Metrics: far-detector 1-5 GeV pull EXCESS over the uncorrupted case with the same remedy (bias the remedy
leaves), relative sd (the price), and, for R0 and the best remedy, pseudo-experiment coverage.

Usage:  python -I misspec_remedies.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import hpmisspec as H  # noqa: E402  (builds model and nature)
from hpmorph import field as fd  # noqa: E402
from hpmorph import globalfit as gf  # noqa: E402

FAST = H.FAST
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "misspec_remedies" + ("_fast" if FAST else ""))
os.makedirs(OUT, exist_ok=True)
log, R = [], {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def dump():
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")


MODEL = gf.GlobalModel(H.L0, H.GROUPS)
KP = fd.prior_cov(H.HYPER0)[:fd.N_PROD, :fd.N_PROD]


def with_cov(ds_thin, newC):
    return [gf.Dataset(d.name, "thin", d.obj, d.y, newC.get(d.name, d.C_data)) for d in ds_thin]


def hierarchical(ds_thin, mode="asimov"):
    """Type-II ML for per-dataset (tau_k, s_k) with the field prior marginalised."""
    M = [d.obj.M.tocsr()[:, :fd.N_PROD] for d in ds_thin]
    Mall = __import__("scipy.sparse", fromlist=["vstack"]).vstack(M).tocsr()
    y = np.concatenate([d.y for d in ds_thin])
    S0 = (Mall @ KP) @ Mall.T
    S0 = np.asarray(S0)
    sl, o = [], 0
    for d in ds_thin:
        sl.append(slice(o, o + d.n)); o += d.n
    taus0 = np.array([d.obj.norm for d in ds_thin])
    CN = np.zeros((o, o))
    for i, d in enumerate(ds_thin):
        CN[sl[i], sl[i]] = getattr(d.obj, "C_true", d.C_data)
    CNL = np.linalg.cholesky(CN)
    nd = len(ds_thin)

    def build(v):
        lt, ls = v[:nd], v[nd:]
        S = S0.copy()
        for i, d in enumerate(ds_thin):
            S[sl[i], sl[i]] += np.exp(2 * ls[i]) * d.C_data + np.exp(2 * lt[i]) * np.ones((d.n, d.n))
        return S

    def nll(v):
        S = build(v)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 1e10
        z = np.linalg.solve(L, y)
        if mode == "asimov":
            # expected log-likelihood over the measurement noise (an Asimov set has none, and a variance
            # fitted to it would collapse): E[y^T S^-1 y] = y0^T S^-1 y0 + tr(S^-1 C_noise)
            Li = np.linalg.inv(L)
            extra = np.sum((Li @ CNL) ** 2)
        else:
            extra = 0.0
        lt, ls = v[:nd], v[nd:]
        pen = 0.5 * np.sum((np.exp(lt) / (2 * taus0)) ** 2) + 0.5 * np.sum((ls / 0.5) ** 2)
        return 0.5 * (z @ z + extra) + np.log(np.diag(L)).sum() + pen

    v0 = np.concatenate([np.log(0.3 * taus0), np.zeros(nd)])
    res = minimize(nll, v0, method="L-BFGS-B",
                   bounds=[(np.log(1e-4), np.log(0.5))] * nd + [(np.log(0.5), np.log(5.0))] * nd)
    tau, s = np.exp(res.x[:nd]), np.exp(res.x[nd:])
    newC = {d.name: s[i] ** 2 * d.C_data + tau[i] ** 2 * np.ones((d.n, d.n)) for i, d in enumerate(ds_thin)}
    return newC, dict(zip([d.name for d in ds_thin], zip(tau.tolist(), s.tolist())))


def apply(remedy, ds_t, ds_n, mode="asimov", p_init=None):
    """-> (fit result, thin datasets used, near-detector datasets used, info).
    R5 (better candle) is a different DATA set: build ds_n with nd_datasets(..., cand=CAND5)."""
    info = {}
    if remedy == "R4":
        ds_t = with_cov(ds_t, {d.name: d.C_data + 3 * d.obj.norm ** 2 * np.ones((d.n, d.n)) for d in ds_t})
    if remedy == "R2":
        newC, info = hierarchical(ds_t, mode)
        ds_t = with_cov(ds_t, newC)
    res = gf.fit(MODEL, ds_t + ds_n, "robust", p_init=p_init, max_iter=25)
    if remedy in ("R1", "R3"):
        loo = gf.loo_linear(MODEL, res, ds_t + ds_n)
        if remedy == "R1":
            newC = {}
            for d in ds_t:
                c2 = loo[d.name][2] + (d.n if mode == "asimov" else 0.0)
                s2 = max(1.0, c2 / d.n)
                newC[d.name] = s2 * d.C_data
                info[d.name] = float(np.sqrt(s2))
            ds_t = with_cov(ds_t, newC)
        else:
            keep = []
            for d in ds_t:
                c2, k = loo[d.name][0], loo[d.name][1]
                z = gf.median_z(c2, k) if mode == "asimov" else float(stats.norm.isf(max(stats.chi2.sf(c2, k), 1e-300)))
                if z < 3:
                    keep.append(d)
                else:
                    info[d.name] = z
            ds_t = keep
        res = gf.fit(MODEL, ds_t + ds_n, "robust", p_init=res.p, max_iter=25)
    return res, ds_t, ds_n, info


def fd_pull(res, TG):
    dm = H.damage(MODEL, res, TG)
    return dm["FD pull"], dm["FD rel bias"], dm["FD rel sd"]


CAND5 = (0.01, 0.02)


def nd_for(rm, N, rng_=None):
    return H.nd_datasets(N, 1e8, "XC", rng_, cand=CAND5 if rm == "R5" else (0.03, 0.04))[0]


REMEDIES = ["R0", "R1", "R2", "R3", "R4", "R5"]
CASES = [("A", 3), ("A", 5), ("B", 3), ("B", 5)]
N_LIST = [4] if FAST else [4, 16]


def main():
    t0 = time.time()
    say("== remedies, Asimov, 1e8, XC: far-detector 1-5 GeV pull excess over the uncorrupted case (same remedy) ==")
    R["asimov"] = {}
    for N in N_LIST:
        TG = H.targets(H.positions(N))
        nulls = {}
        for case, k in [("A", 0)] + CASES:
            lib = H.build_lib(case, k)
            TG = H.targets(H.positions(N))
            ds_t = H.thin_datasets(lib)
            row = []
            for rm in REMEDIES:
                res, _, _, info = apply(rm, ds_t, nd_for(rm, N))
                pull, bias, sd = fd_pull(res, TG)
                if k == 0:
                    nulls[rm] = (pull, bias)
                ex = pull - nulls[rm][0]
                R["asimov"][f"{case}|{k}|{N}|{rm}"] = dict(pull=pull, pull_excess=ex, bias_excess=bias - nulls[rm][1],
                                                           rel_sd=sd, info=info)
                row.append(f"{rm} {ex:+5.2f} (sd {sd:.3f})")
            say(f"  [{case} k={k} N={N:2d}] " + " | ".join(row))
            dump()
    say(f"  ({time.time() - t0:.0f}s)")

    # coverage at the silent-region edge
    say(f"\n== pseudo-experiment coverage, 1e8, XC, N=4 ({H.N_PE * 2} PEs) ==")
    R["PE"] = {}
    N = 4
    for case, k in [("A", 0), ("A", 3), ("B", 3)]:
        lib = H.build_lib(case, k)
        TG = H.targets(H.positions(N))
        for rm in ["R0", "R2", "R5"]:
            pulls, info_s = [], []
            for i in range(H.N_PE * 2):
                r_ = np.random.default_rng(2100 + i)
                dt = H.thin_datasets(lib, r_); dn = nd_for(rm, N, r_)
                res, _, _, info = apply(rm, dt, dn, mode="observed")
                pulls.append(fd_pull(res, TG)[0])
            p = np.array(pulls)
            R["PE"][f"{case}|{k}|{rm}"] = dict(mean=float(p.mean()), rms=float(np.sqrt(np.mean(p ** 2))),
                                               cover68=float(np.mean(np.abs(p) < 1)), n=len(p))
            say(f"  [{case} k={k} {rm}] pull mean {p.mean():+.2f} rms {np.sqrt(np.mean(p ** 2)):.2f} "
                f"within 1 sd {np.mean(np.abs(p) < 1):.2f} (n={len(p)})")
            dump()
    H.set_nature([])
    say(f"\ntotal {time.time() - t0:.0f}s")
    dump()


if __name__ == "__main__":
    main()
