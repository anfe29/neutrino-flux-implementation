"""Kernel T_theta(E_nu, x | h): neutrinos per target-exit hadron, by hadron bin h.

h = (species, momentum, angle, production z).  The kernel is built from the
base-weighted sample; the hadron-production weights enter only through the
fold with n(h; nu), never through the kernel itself.
"""
from __future__ import annotations

import numpy as np

from .beamline import LBNF_LIKE, NE, histogram

COARSE = dict(
    p=np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50, 121.0]),
    th=np.array([0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.13, 0.2, 0.3, 0.5, 3.2]),
    z=np.array([-1, 0.3, 0.6, 5.0]),
)


def refine(binning, factor=2):
    """Split every momentum and angle bin into `factor` pieces."""
    out = {}
    for k, e in binning.items():
        if k == "z":
            out[k] = e
            continue
        pieces = [np.linspace(a, b, factor + 1)[:-1] for a, b in zip(e[:-1], e[1:])]
        out[k] = np.append(np.concatenate(pieces), e[-1])
    return out


def row_index(h, binning=COARSE, split_ancestry=True):
    """Kernel row for every exit hadron, and the number of rows.

    split_ancestry: separate rows for hadrons made by the primary proton and
    for tertiaries.  The two classes carry different HP weights (different
    data and nuisance parameters) and different kernels (different
    production points), so mixing them in one row breaks the factorisation.
    """
    th = np.hypot(h["tx"], h["ty"])
    ip = np.clip(np.digitize(h["p"], binning["p"]) - 1, 0, len(binning["p"]) - 2)
    it = np.clip(np.digitize(th, binning["th"]) - 1, 0, len(binning["th"]) - 2)
    iz = np.clip(np.digitize(h["z0"], binning["z"]) - 1, 0, len(binning["z"]) - 2)
    npb, ntb, nzb = len(binning["p"]) - 1, len(binning["th"]) - 1, len(binning["z"]) - 1
    row = ((h["sp"] * npb + ip) * ntb + it) * nzb + iz
    nrow = 2 * npb * ntb * nzb
    if split_ancestry:
        row = row + nrow * (h["treg"] >= 0)
        nrow *= 2
    return row, nrow


def hadron_yield(h, row, n_rows, hp_weights=None):
    """n(h; nu): exit hadrons per POT in each kernel row."""
    w = h["w0"] if hp_weights is None else h["w0"] * hp_weights
    return np.bincount(row, weights=w, minlength=n_rows)


def build_kernel(h, cfg, udec, row, n_rows, return_neff=False, geo=LBNF_LIKE):
    """T[row, det, E] = neutrinos per m^2 per exit hadron in that row (base model).

    return_neff: also return the effective number of entries per (row, det),
    used to decide where moment morphing is statistically safe.
    """
    H, H2 = histogram(h, cfg, udec, row, n_rows, h["w0"], geo)
    n0 = hadron_yield(h, row, n_rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(n0[:, None, None] > 0, H / n0[:, None, None], 0.0)
        neff = np.where(H2.sum(-1) > 0, H.sum(-1) ** 2 / H2.sum(-1), 0.0)
    return (T, neff) if return_neff else T


def fold_residual(h, cfg, udec, row, n_rows, hp_weights):
    """fold - direct, computed exactly as sum_i w_det,i w0_i (Wbar_row(i) - W_i), with its error.

    Within a row the terms average to zero unless the HP weight is correlated
    with where the neutrino lands, so chi2/ndf ~ 1 means the factorisation
    holds at this statistical precision and chi2/ndf >> 1 means it is biased.
    """
    n0 = hadron_yield(h, row, n_rows)
    nw = hadron_yield(h, row, n_rows, hp_weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        wbar = np.where(n0 > 0, nw / n0, 0.0)
    r, r2 = histogram(h, cfg, udec, np.zeros(h["n"], int), 1, h["w0"] * (wbar[row] - hp_weights))
    return r[0], np.sqrt(r2[0])


def fold(T, n_h):
    """Phi[det, E] = sum_h T[h, det, E] * n(h)."""
    return np.tensordot(n_h, T, axes=(0, 0))


def kernel_from_cache(cache, h, row, n_rows, p=None):
    """Kernel from a stored transport cache (see beamline.transport_cache).

    p: optional per-hadron bootstrap multiplicities (Poisson(1) draws).  The
    same p must be used for the hadron yields n(h; nu) that the kernel is
    folded with, so numerator and denominator fluctuate together.
    """
    nb = cache["ndet"] * NE
    w0 = h["w0"] if p is None else h["w0"] * p
    flat = row[cache["had"]].astype(np.int64) * nb + cache["bin"]
    H = np.bincount(flat, weights=cache["w"] * w0[cache["had"]], minlength=n_rows * nb)
    n0 = np.bincount(row, weights=w0, minlength=n_rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = np.where(n0[:, None] > 0, H.reshape(n_rows, nb) / n0[:, None], 0.0)
    return T.reshape(n_rows, cache["ndet"], NE)


def direct_from_cache(cache, h, weight):
    """Event-by-event flux (n_det, nE) from a transport cache; weight = per-hadron w0 * W."""
    nb = cache["ndet"] * NE
    f = np.bincount(cache["bin"], weights=cache["w"] * weight[cache["had"]], minlength=nb)
    return f.reshape(cache["ndet"], NE)
