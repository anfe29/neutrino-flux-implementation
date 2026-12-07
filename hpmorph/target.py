"""Toy target stage: run ONCE, store target-exit hadrons with their ancestry.

Each exit hadron carries
  species, momentum, direction, production point          -> kernel index (theta-side)
  pbin / preg   : NA61 bin (or uncovered region) of the primary vertex
  treg          : tertiary-vertex region (-1 if produced directly by the proton)
  ell, lam      : path used for attenuation reweighting
  pxf, ppt      : primary-vertex xF, pT (for tertiaries: the parent's primary vertex)
  txf, tpt, tpinc : tertiary-vertex xF, pT and incident (parent) momentum; -1 for direct hadrons
                                                           -> hadron weight (nu-side)
The split is the whole point: nothing in the first group depends on nu,
nothing in the second depends on the beam configuration.
"""
from __future__ import annotations

import numpy as np

from .hadprod import BASE, MASS, P_BEAM, SPECIES, na61_bin

L_TARGET = 0.95      # m
R_TARGET = 0.0074    # m
LAMBDA_P = 0.45      # m, proton interaction length in graphite (toy)
LAMBDA_H = 0.55      # m, secondary interaction length (toy)
BEAM_SIGMA = 0.0012  # m
MULT_TERT = 1.1      # pi+ per reinteracting secondary (toy)
P_MIN_TERT = 1.0     # GeV, tertiaries below this are dropped


def _directions(pt, pl, rng):
    phi = 2 * np.pi * rng.random(pt.size)
    th = np.arctan2(pt, pl)
    return th * np.cos(phi), th * np.sin(phi)


def _path_to_exit(x0, y0, z0, tx, ty, length=L_TARGET):
    """Path length (m) from production point to leaving the target cylinder."""
    t = np.hypot(tx, ty) + 1e-12
    r0 = np.hypot(x0, y0)
    lat = np.clip(R_TARGET - r0, 0, None) / t
    return np.minimum(length - z0, lat)


def run_target_stage(n_per_species=200_000, seed=1, length=L_TARGET):
    """Target stage for a graphite target of the given length (m).  Different
    facilities get different samples (different seed and length) but the same
    ancestry fields, so the same hadron-production weight function applies."""
    rng = np.random.default_rng(seed)
    p_int = 1.0 - np.exp(-length / LAMBDA_P)  # fraction of protons interacting
    out = {k: [] for k in ("sp", "p", "tx", "ty", "x0", "y0", "z0", "w0",
                           "pbin", "preg", "treg", "ell", "lam", "pxf", "ppt",
                           "txf", "tpt", "tpinc")}

    def add(**kw):
        for k, v in kw.items():
            out[k].append(np.asarray(v))

    for k, s in enumerate(SPECIES):
        n = n_per_species
        xf, pt = BASE[s].sample(n, rng)
        pl = np.maximum(xf * P_BEAM, 0.05)
        p = np.hypot(pl, pt)
        tx, ty = _directions(pt, pl, rng)
        # interaction point: exponential, truncated to the target
        z0 = -LAMBDA_P * np.log(1 - rng.random(n) * p_int)
        x0 = BEAM_SIGMA * rng.standard_normal(n)
        y0 = BEAM_SIGMA * rng.standard_normal(n)
        w0 = np.full(n, BASE[s].mult * p_int / n)       # hadrons per POT
        pbin, preg = na61_bin(xf, pt, k)
        ell = _path_to_exit(x0, y0, z0, tx, ty, length)
        # secondary reinteraction (base MC cross section)
        l_int = -LAMBDA_H * np.log(1 - rng.random(n))
        surv = l_int > ell
        add(sp=np.full(surv.sum(), k), p=p[surv], tx=tx[surv], ty=ty[surv],
            x0=x0[surv], y0=y0[surv], z0=z0[surv], w0=w0[surv],
            pbin=pbin[surv], preg=preg[surv], treg=np.full(surv.sum(), -1),
            ell=ell[surv], lam=np.full(surv.sum(), LAMBDA_H), pxf=xf[surv], ppt=pt[surv],
            txf=np.full(surv.sum(), -1.0), tpt=np.full(surv.sum(), -1.0), tpinc=np.full(surv.sum(), -1.0))
        if s != "pip":
            continue
        # tertiaries from reinteracting pi+  (one sampled pi+ per reinteraction, weighted)
        m = ~surv & (p > 2 * P_MIN_TERT)
        nm = m.sum()
        xf_t, pt_t = BASE["pip"].sample(nm, rng)
        pl_t = xf_t * p[m]
        keep = pl_t > P_MIN_TERT
        idx = np.flatnonzero(m)[keep]
        xf_t, pt_t, pl_t = xf_t[keep], pt_t[keep], pl_t[keep]
        dtx, dty = _directions(pt_t, pl_t, rng)
        li = l_int[idx]
        x1 = x0[idx] + tx[idx] * li
        y1 = y0[idx] + ty[idx] * li
        z1 = z0[idx] + li
        ttx, tty = tx[idx] + dtx, ty[idx] + dty
        # tertiaries leave without further interaction in this toy
        treg = np.digitize(xf_t, [0.1, 0.3])
        add(sp=np.zeros(idx.size, int), p=np.hypot(pl_t, pt_t), tx=ttx, ty=tty,
            x0=x1, y0=y1, z0=z1, w0=w0[idx] * MULT_TERT,
            pbin=pbin[idx], preg=preg[idx], treg=treg,
            ell=li, lam=np.full(idx.size, LAMBDA_H), pxf=xf[idx], ppt=pt[idx],
            txf=xf_t, tpt=pt_t, tpinc=p[idx])

    h = {k: np.concatenate(v) for k, v in out.items()}
    for k in ("sp", "pbin", "preg", "treg"):
        h[k] = h[k].astype(int)
    h["n"] = h["p"].size
    return h
