"""Toy atmospheric neutrino flux with full ancestry: the same decay chains as a beam,
different physics around them (primary spectrum, air instead of carbon, decay vs.
re-interaction set by the atmospheric density).

Straight-ahead cascade in an isothermal exponential atmosphere:
  primaries      protons, dN/dE ~ E^-2.7 between 5 and 3000 GeV (sampled log-uniformly, weighted)
  leading proton up to 4 interactions, keeping half its energy each time (fixed inelasticity)
  mesons         one pi+ and one K+ sampled per interaction from the SAME base (x, pT) model as the beam
                 target, weighted by its multiplicity; decay competes with re-interaction:
                   P(no decay between X1 and X2) = (X1/X2)^(eps/E),  eps = m H / (c tau cos(zenith))
  tertiaries     a re-interacting pi+ makes one pi+ (pi+ -> pi+ channel); K+ re-interactions are lost
  neutrinos      pi/K -> mu nu_mu (nu energy uniform in [0, (1 - m_mu^2/m^2) E]);
                 mu -> e nu_e nu_mu before reaching the ground, with the massless decay spectra
  bins           (nu_mu, nu_e) x (cos zenith = 1.0, 0.35) x the beam's energy bins
No geomagnetic cut-off, no muon energy loss, no K0 / three-body decays: a mechanics test, not a flux.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import field as fd
from .beamline import E_EDGES, NE
from .hadprod import BASE, M_MU, MASS

X_GROUND = 1030.0          # g/cm^2, vertical
H_SCALE = 6.4e5            # cm
LAM = {"p": 85.0, "pip": 115.0, "kp": 125.0}   # interaction lengths in air (g/cm^2), base model
CTAU_CM = {"pip": 780.45, "kp": 371.2}
CTAU_MU_CM = 65865.0
BR = {"pip": 0.9999, "kp": 0.6356}
ZENITH = (1.0, 0.35)
FLAVOURS = ("nu_mu", "nu_e")
NDET = len(FLAVOURS) * len(ZENITH)
E_REF = 50.0
IA_AIR = fd.a_index(14.5)
PROJ = {"p": 0, "pip": 1, "kp": 2}
CH = {"pip": 0, "kp": 1}


def _muon_decay_tables():
    y = np.linspace(0, 1, 2001)
    fe = 2 - 6 * y ** 2 + 4 * y ** 3
    fm = 5 / 3 - 3 * y ** 2 + 4 / 3 * y ** 3
    cdf = lambda f: np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(y))]) / np.trapezoid(f, y) if hasattr(np, "trapezoid") else np.trapz(f, y)
    return y, cdf(fe), cdf(fm)


_Y, _CDF_E, _CDF_M = _muon_decay_tables()


def det_index(flavour, zen):
    return flavour * len(ZENITH) + zen


def run_atmos(n_prim=200_000, seed=11, n_gen=4, inel=0.5, e_range=(5.0, 3000.0)):
    """Returns dict(anc, w0, eprim, prim, G (bins x records), ndet)."""
    rng = np.random.default_rng(seed)
    recs = dict(w0=[], eprim=[], prim=[], sp=[], E=[], Xd=[], zen=[])
    nrec = 0
    builder_parts = []           # deferred ancestry calls (need final record indices)
    lo, hi = np.log(e_range[0]), np.log(e_range[1])

    for iz, c in enumerate(ZENITH):
        xg = X_GROUND / c
        E_p = np.exp(rng.uniform(lo, hi, n_prim))
        w_prim = E_p ** -1.7 * (hi - lo) / n_prim
        prim = np.arange(n_prim) + iz * n_prim
        X = np.zeros(n_prim)
        hist_E, hist_dX = [], []
        for g in range(n_gen):
            dX = LAM["p"] * rng.exponential(size=n_prim)
            X = X + dX
            Eg = E_p * inel ** g
            hist_E.append(Eg); hist_dX.append(dX)
            alive = X < xg
            for s in ("pip", "kp"):
                ia_ = np.flatnonzero(alive)
                x, pt = BASE[s].sample(ia_.size, rng)
                Em = x * Eg[ia_]
                keep = Em > 0.3
                ia_, x, pt, Em = ia_[keep], x[keep], pt[keep], Em[keep]
                Xp = X[ia_]
                w = w_prim[ia_] * BASE[s].mult
                eps = MASS[s] * H_SCALE / CTAU_CM[s] / c
                Xd = Xp * rng.random(ia_.size) ** (-Em / eps)
                Xi = Xp + LAM[s] * rng.exponential(size=ia_.size)
                dec = (Xd < Xi) & (Xd < xg)
                # proton history common to every meson from generation g
                proton_hist = [(hist_E[k][ia_], hist_dX[k][ia_]) for k in range(g + 1)]

                def add_records(sel, Edec, Xdec, extra):
                    nonlocal nrec
                    n = int(sel.sum())
                    if n == 0:
                        return
                    rows = np.arange(nrec, nrec + n)
                    recs["w0"].append(w[sel] * extra.get("wmul", 1.0))
                    recs["eprim"].append(E_p[ia_][sel]); recs["prim"].append(prim[ia_][sel])
                    recs["sp"].append(np.full(n, extra["species"])); recs["E"].append(Edec)
                    recs["Xd"].append(Xdec); recs["zen"].append(np.full(n, iz))
                    calls = [("production", rows, CH[s], x[sel], pt[sel], Eg[ia_][sel], IA_AIR)]
                    for Ek, dXk in proton_hist:
                        calls.append(("interaction", rows, PROJ["p"], Ek[sel], IA_AIR, 1.0))
                        calls.append(("path", rows, PROJ["p"], Ek[sel], IA_AIR, dXk[sel] / LAM["p"]))
                    calls += extra["calls"](rows, sel)
                    builder_parts.append(calls)
                    nrec += n

                # direct decays
                add_records(dec, Em[dec], Xd[dec],
                            dict(species=0 if s == "pip" else 1,
                                 calls=lambda rows, sel: [("path", rows, PROJ[s], Em[sel], IA_AIR, (Xd[sel] - Xp[sel]) / LAM[s])]))
                if s != "pip":
                    continue
                # re-interacting pi+ -> one tertiary pi+
                it = ~dec & (Xi < xg)
                xt, ptt = BASE["pip"].sample(int(it.sum()), rng)
                full_xt = np.zeros(ia_.size); full_pt = np.zeros(ia_.size)
                full_xt[it], full_pt[it] = xt, ptt
                Et = full_xt * Em
                Xd_t = Xi * rng.random(ia_.size) ** (-np.maximum(Et, 1e-6) / eps)
                Xi_t = Xi + LAM["pip"] * rng.exponential(size=ia_.size)
                tdec = it & (Et > 0.3) & (Xd_t < Xi_t) & (Xd_t < xg)

                def tert_calls(rows, sel):
                    return [("production", rows, 2, full_xt[sel], full_pt[sel], Em[sel], IA_AIR),
                            ("interaction", rows, PROJ["pip"], Em[sel], IA_AIR, 1.0),
                            ("path", rows, PROJ["pip"], Em[sel], IA_AIR, (Xi[sel] - Xp[sel]) / LAM["pip"]),
                            ("path", rows, PROJ["pip"], Et[sel], IA_AIR, (Xd_t[sel] - Xi[sel]) / LAM["pip"])]

                add_records(tdec, Et[tdec], Xd_t[tdec],
                            dict(species=0, wmul=BASE["pip"].mult, calls=tert_calls))

    rec = {k: np.concatenate(v) for k, v in recs.items()}
    n = rec["w0"].size
    b = fd.AncestryBuilder(n)
    for calls in builder_parts:
        for call in calls:
            getattr(b, call[0])(*call[1:])
    anc = b.build()

    # neutrinos from each record
    rows, bins, vals = [], [], []
    sp_name = np.array(["pip", "kp"])[rec["sp"]]
    m = np.where(rec["sp"] == 0, MASS["pip"], MASS["kp"])
    br = np.where(rec["sp"] == 0, BR["pip"], BR["kp"])
    r = (M_MU / m) ** 2
    enu = rng.random(n) * (1 - r) * rec["E"]
    emu = rec["E"] - enu

    def put(rr, E, w, flav):
        ib = np.digitize(E, E_EDGES) - 1
        ok = (ib >= 0) & (ib < NE) & (w > 0)
        rows.append(rr[ok]); bins.append((det_index(flav, rec["zen"][rr[ok]]) * NE + ib[ok]))
        vals.append(w[ok])

    allr = np.arange(n)
    put(allr, enu, br, 0)
    cz = np.array(ZENITH)[rec["zen"]]
    eps_mu = M_MU * H_SCALE / CTAU_MU_CM / cz
    pdec = 1.0 - (rec["Xd"] / (X_GROUND / cz)) ** (eps_mu / emu)
    ye = np.interp(rng.random(n), _CDF_E, _Y)
    ym = np.interp(rng.random(n), _CDF_M, _Y)
    put(allr, ye * emu, br * pdec, 1)
    put(allr, ym * emu, br * pdec, 0)
    G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(bins), np.concatenate(rows))), shape=(NDET * NE, n))
    return dict(anc=anc, w0=rec["w0"], eprim=rec["eprim"], prim=rec["prim"], G=G, ndet=NDET,
                n_prim=n_prim * len(ZENITH))
