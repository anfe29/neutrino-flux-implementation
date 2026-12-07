"""Flux / cross-section / detector degeneracy in RECONSTRUCTED energy (unoscillated flux).

Every earlier test fitted near-detector rates in true neutrino energy.  Here the near detector measures
rates in reconstructed energy:  y_i = R (sigma * Phi_i),  with one interaction+detector response R that is
the same at every position (hpmorph/response.py).  The question: does the flux / cross-section separation
that works in true energy survive smearing, and what happens when R itself is mis-modelled?

Configurations (all: thin-target data + sigma(E) block + nu-e candle, robust treatment):
  TE   near-detector data in TRUE energy (the earlier tests; reference)
  RC   reco energy, response modelled correctly, response fixed
  RW   reco energy, nature's response differs (scale +1%, non-QE missing energy 0.15 -> 0.20, QE fraction
       logit -0.5, resolution x1.10: all within 1 sigma of the response prior), response FIXED at nominal
  RWP  as RW, the 4 response parameters free (priors: 2%, 0.05, 0.5, 20%)
  RWX  as RWP, and nature has a component the parametrisation cannot make: 6% of non-QE events lose ~50%
Targets:
  far-detector TRUE flux 1-5 GeV (what a flux release quotes)        -> pull, relative sd
  far-detector RECO event rate 1-5 GeV (what the oscillation fit needs) -> pull
  sigma(E) shape error; response-parameter pulls; near-detector chi2 excess over RC (detection)
  PRISM, data-driven: far-detector reco rate from the near-detector reco DATA combined with coefficients
  fitted on the nominal true-energy fluxes, plus a model correction for the flux-mismatch residual.
Usage:  python -I degeneracy_reco.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import hpmisspec as H  # noqa: E402  (builds the flux model and nature)
from hpmorph import globalfit as gf  # noqa: E402
from hpmorph import response as rs  # noqa: E402

FAST = H.FAST
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "reco" + ("_fast" if FAST else ""))
os.makedirs(OUT, exist_ok=True)
log, R = [], {}
N_LIST = [1, 4, 16] if FAST else [1, 2, 4, 8, 16]
EXPOS = [1e8] if FAST else [1e6, 1e8]
N_PE = 4 if FAST else 10


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def dump():
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "log.txt"), "w").write("\n".join(log) + "\n")


T_TRUE = np.array([0.5, 1.0, -1.0, np.log(1.10) / 0.2])
GROUPS = dict(H.GROUPS, resp=rs.NP)
MODEL = gf.GlobalModel(H.L0, GROUPS)
NPOS, NE, EC = H.NPOS, H.NE, H.EC
SIG1 = np.exp(H.LN_SIG)
B_FD = H.B1 * H.X_PRIOR
S15 = H.S15

RESP_MODEL = {16: rs.Response(NPOS), 1: rs.Response(1)}
NATURE = {
    "RC": (np.zeros(4), 0.0),
    "RW": (T_TRUE, 0.0),
    "RWP": (T_TRUE, 0.0),
    "RWX": (T_TRUE, 0.06),
}
R_NAT = {k: rs.matrix(t, fx) for k, (t, fx) in NATURE.items()}
R0 = rs.matrix(np.zeros(4))
R0B = np.kron(np.eye(NPOS), R0)
say(f"response built; truth theta = {np.round(T_TRUE, 2)}")

lib = H.build_lib("A", 0)          # clean thin-target data, clean nature
THIN = H.thin_datasets(lib)
THIN_N = None


def nd_reco(N, expo, cfg, rng_=None):
    pos = H.positions(N)
    m = H.nd_mask(pos)
    RtB = np.kron(np.eye(NPOS), R_NAT[cfg])
    rate_full = RtB @ (H.SIG_ND * H.NAT["ND"])
    rate = rate_full[m]
    r0 = (H.SIG_ND * H.NAT["ND"]).reshape(NPOS, NE)[0][H.MASK_ND_ALL[0]].sum()
    pot = expo / (len(pos) * r0)
    C = np.diag(rate / pot) + np.diag((0.005 * rate) ** 2)
    y = rate.copy()
    if rng_ is not None:
        y = rate * np.exp(0.02 * rng_.standard_normal()) + np.linalg.cholesky(C) @ rng_.standard_normal(rate.size)
    W = H.sel_rows(m) @ R0B * H.SIG_ND[None, :]
    nd = gf.Dataset("LBNF ND", "flux", H.OBJ["ND"], y, C, mask=m, group="beam", C_mc=H.mc([("ND", W)]),
                    norm=0.02, disc=0.01, xsec_group="xsec", xsec_basis=H.B_ND,
                    resp=RESP_MODEL[16], resp_group="resp" if cfg in ("RWP", "RWX") else None)
    cand = H.nd_datasets(N, expo, "XC", rng_)[0][1]
    return [nd, cand], pos, pot, rate_full


def fd_reco_target(res, cfg):
    """Far-detector reco rate 1-5 GeV: mean, sd, truth."""
    rg = "resp" if cfg in ("RWP", "RWX") else None
    item = ("flux", H.OBJ["FD"], S15, "beam", None, 0.0, "xsec", B_FD, RESP_MODEL[1], rg)
    f, J = MODEL.eval([item], res.p)
    mean, Jt = f.sum(), J.sum(0, keepdims=True)
    W = (S15[None, :].astype(float) @ R0) * SIG1[None, :]
    var = float(res.post_cov_of(Jt)[0, 0] + H.mc([("FD", W)])[0, 0]
                + ((W ** 2) @ H.OBJ["FD"].response_var(None, None)).sum())
    truth = float((R_NAT.get(cfg, R0) @ (SIG1 * H.NAT["FD"]))[S15].sum())
    return float(mean), float(np.sqrt(var)), truth


def prism_data_driven(pos, rate_full, pot, cfg, res=None):
    """FD reco rate 1-5 GeV from ND reco data (noiseless here) + model correction of the flux mismatch."""
    A = np.stack([H.PHI0["ND"].reshape(NPOS, NE)[i][H.PSEL] for i in pos], 1)
    b = H.PHI0["FD"][H.PSEL]
    sc = np.abs(A).max(0)
    As = A / sc
    lam = 1e-3 * np.trace(As.T @ As) / len(pos)
    c = np.linalg.solve(As.T @ As + lam * np.eye(len(pos)), As.T @ b) / sc
    nd = rate_full.reshape(NPOS, NE)
    comb = sum(ci * nd[i] for ci, i in zip(c, pos))
    resid_flux = H.PHI0["FD"] - sum(ci * H.PHI0["ND"].reshape(NPOS, NE)[i] for ci, i in zip(c, pos))
    pred = comb + R0 @ resid_flux                         # nominal model: sigma = 1, R = R0
    truth = (R_NAT.get(cfg, R0) @ (SIG1 * H.NAT["FD"]))
    stat = np.sqrt(sum(ci ** 2 * nd[i] / pot for ci, i in zip(c, pos)))
    corr = (R0 @ resid_flux)[S15].sum()
    out = dict(bias=float(pred[S15].sum() / truth[S15].sum() - 1),
               stat=float(np.sqrt((stat[S15] ** 2).sum()) / truth[S15].sum()),
               correction_frac=float(corr / truth[S15].sum()))
    if res is not None:
        # hybrid: the flux-mismatch correction from the FITTED model (flux, sigma(E), response), as in
        # DUNE-PRISM; the near-detector normalisation parameter is a detector effect and is left out
        rg = "resp" if cfg in ("RWP", "RWX") else None
        allnd = np.ones(NPOS * NE, bool); allfd = np.ones(NE, bool)
        nd_m = MODEL.eval([("flux", H.OBJ["ND"], allnd, "beam", None, 0.0, "xsec", H.B_ND, RESP_MODEL[16], rg)],
                          res.p, need_jac=False).reshape(NPOS, NE)
        fd_m = MODEL.eval([("flux", H.OBJ["FD"], allfd, "beam", None, 0.0, "xsec", B_FD, RESP_MODEL[1], rg)],
                          res.p, need_jac=False)
        pred_h = comb + fd_m - sum(ci * nd_m[i] for ci, i in zip(c, pos))
        out["bias_hybrid"] = float(pred_h[S15].sum() / truth[S15].sum() - 1)
    return out


def evaluate(res, cfg, pos):
    TG = H.targets(pos)
    dm = H.damage(MODEL, res, TG)
    out = dict(FD_true_pull=dm["FD pull"], FD_true_bias=dm["FD rel bias"], FD_true_sd=dm["FD rel sd"])
    if cfg != "TE":
        m, sd, tr = fd_reco_target(res, cfg)
        out.update(FD_reco_pull=(m - tr) / sd, FD_reco_bias=m / tr - 1, FD_reco_sd=sd / tr)
    d_, t_ = MODEL.split(res.p)
    a = t_["xsec"] * H.X_PRIOR
    true = np.interp(H.X_NODES, H.LNE, H.LN_SIG)
    k2 = int(np.argmin(np.abs(H.X_NODES - np.log(2.0))))
    inr = (H.X_NODES >= np.log(0.5)) & (H.X_NODES <= np.log(8.0))
    out["xsec_shape_err"] = float(np.sqrt(np.mean((((a - a[k2]) - (true - true[k2]))[inr]) ** 2)))
    out["xsec_norm"] = float(a[k2] - true[k2])
    if cfg in ("RWP", "RWX"):
        ab, nb = MODEL.off["resp"]
        Jt = np.zeros((nb, MODEL.npar)); Jt[:, ab:ab + nb] = np.eye(nb)
        sd = np.sqrt(np.diag(res.post_cov_of(Jt)))
        out["resp_pulls"] = ((res.p[ab:ab + nb] - T_TRUE) / sd).tolist()
        out["resp_sd"] = sd.tolist()
    return out


def main():
    t0 = time.time()
    # thin-only reference
    res_thin = gf.fit(MODEL, THIN, "robust")
    m, sd, tr = fd_reco_target(res_thin, "RW")
    R["thin_only"] = dict(FD_reco_sd=sd / tr)
    _, cov = gf.predict(MODEL, res_thin, H.targets(H.positions(16))[1])
    R["thin_only"]["FD_true_sd"] = float(np.sqrt(cov[0, 0]) / H.NAT["FD"][S15].sum())
    say(f"thin-target data only: FD true flux 1-5 GeV sd {R['thin_only']['FD_true_sd']:.3f}, "
        f"FD reco rate sd {R['thin_only']['FD_reco_sd']:.3f} (prior sigma(E) and response)")

    say("\n== Asimov scan ==")
    R["scan"] = {}
    chi_rc = {}
    P0 = {}
    for expo in EXPOS:
        for N in N_LIST:
            for cfg in ["TE", "RC", "RW", "RWP", "RWX"]:
                t1 = time.time()
                if cfg == "TE":
                    ds_n, pos, _ = H.nd_datasets(N, expo, "XC")
                    rate_full = pot = None
                else:
                    ds_n, pos, pot, rate_full = nd_reco(N, expo, cfg)
                res = gf.fit(MODEL, THIN + ds_n, "robust", p_init=P0.get((expo, N)), max_iter=30)
                if cfg == "RC":
                    P0[(expo, N)] = res.p
                ev = evaluate(res, cfg, pos)
                c2, n = res.chi2[ds_n[0].name]
                ev["nd_chi2"], ev["nd_n"] = c2, n
                if cfg == "RC":
                    chi_rc[(expo, N)] = c2
                if cfg in ("RW", "RWP", "RWX"):
                    ev["nd_excess_z"] = gf.median_z(max(c2 - chi_rc[(expo, N)], 0), n)
                if rate_full is not None:
                    ev["prism"] = prism_data_driven(pos, rate_full, pot, cfg, res)
                ev["iters"] = res.iters
                R["scan"][f"{expo:.0e}|{N}|{cfg}"] = ev
                s = (f"  [{expo:.0e} N={N:2d} {cfg:3s}] ({time.time() - t1:5.1f}s, {res.iters} it) FD true pull {ev['FD_true_pull']:+6.2f} "
                     f"bias {ev['FD_true_bias']:+.3f} sd {ev['FD_true_sd']:.3f}")
                if cfg != "TE":
                    s += f" | FD reco pull {ev['FD_reco_pull']:+6.2f} bias {ev['FD_reco_bias']:+.3f} sd {ev['FD_reco_sd']:.3f}"
                s += f" | xsec shape {ev['xsec_shape_err']:.3f} norm {ev['xsec_norm']:+.3f} | ND chi2 {c2:7.1f}/{n}"
                if "nd_excess_z" in ev:
                    s += f" (excess z {ev['nd_excess_z']:.1f})"
                if "resp_pulls" in ev:
                    s += " | resp pulls " + " ".join(f"{v:+.1f}" for v in ev["resp_pulls"]) + \
                         " sd " + " ".join(f"{v:.2f}" for v in ev["resp_sd"])
                if "prism" in ev:
                    s += (f" | PRISM reco bias: nominal corr {ev['prism']['bias']:+.4f}, fitted corr {ev['prism']['bias_hybrid']:+.4f}"
                          f" (stat {ev['prism']['stat']:.4f})")
                say(s)
                dump()

    say(f"\n== coverage: {N_PE} pseudo-experiments, 1e8, RWP and RWX ==")
    R["PE"] = {}
    for N in ([4] if FAST else [4, 16]):
        pos = H.positions(N)
        for cfg in ["RWP", "RWX"]:
            pt, pr = [], []
            for i in range(N_PE):
                r_ = np.random.default_rng(3100 + i)
                thin = H.thin_datasets(lib, r_)
                ds_n, _, _, _ = nd_reco(N, 1e8, cfg, r_)
                res = gf.fit(MODEL, thin + ds_n, "robust", p_init=P0.get((1e8, N)), max_iter=30)
                ev = evaluate(res, cfg, pos)
                pt.append(ev["FD_true_pull"]); pr.append(ev["FD_reco_pull"])
            pt, pr = np.array(pt), np.array(pr)
            R["PE"][f"{N}|{cfg}"] = dict(true_mean=pt.mean(), true_rms=np.sqrt(np.mean(pt ** 2)), true_cover=np.mean(np.abs(pt) < 1),
                                         reco_mean=pr.mean(), reco_rms=np.sqrt(np.mean(pr ** 2)), reco_cover=np.mean(np.abs(pr) < 1))
            e = R["PE"][f"{N}|{cfg}"]
            say(f"  [N={N:2d} {cfg}] FD true pull mean {e['true_mean']:+.2f} rms {e['true_rms']:.2f} cover {e['true_cover']:.2f} | "
                f"FD reco pull mean {e['reco_mean']:+.2f} rms {e['reco_rms']:.2f} cover {e['reco_cover']:.2f}")
            dump()
    say(f"\ntotal {time.time() - t0:.0f}s")
    dump()


if __name__ == "__main__":
    main()
