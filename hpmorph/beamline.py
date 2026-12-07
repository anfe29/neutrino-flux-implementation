"""Toy transport stage: two thin-lens horns, a decay pipe, detectors at
several off-axis positions.

The geometry is a `Geometry` object, so the same code describes several
facilities (an LBNF-like beam with DUNE-PRISM positions, a NuMI-like beam
with a NOvA-like off-axis detector, ...).  Every function takes `geo=` and
defaults to the LBNF-like geometry used in the first prototype.

The transport is deterministic given the stored target-exit hadrons and a
fixed set of per-copy random numbers (decay position).  Re-running it at a
different beam configuration therefore re-tracks *identical* hadrons with
*identical* decay draws (common random numbers), so differences between
configurations carry no Monte Carlo noise from the hadron sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hadprod import BR_MUNU, CTAU, M_MU, MASS, SPECIES

E_EDGES = np.geomspace(0.2, 20.0, 61)            # GeV, log bins (shared by all facilities)
U_EDGES = np.log(E_EDGES)
NE = len(E_EDGES) - 1
CHUNK = 250_000


@dataclass(frozen=True)
class Geometry:
    name: str = "LBNF-like"
    z_h1: float = 1.50      # horn 1 position (m)
    k1: float = 3.5         # horn 1 kick (GeV/m^2 per unit current)
    rout1: float = 0.15
    z_h2: float = 10.0
    k2: float = 0.6
    rout2: float = 0.40
    r_shield: float = 0.60
    z_dp0: float = 20.0     # decay pipe
    z_dp1: float = 220.0
    r_dp: float = 1.0
    z_det: float = 574.0
    det_x: tuple = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)   # off-axis positions (m)

    @property
    def ndet(self):
        return len(self.det_x)


LBNF_LIKE = Geometry()
NUMI_LIKE = Geometry(name="NuMI-like", z_h1=1.2, k1=2.6, rout1=0.15, z_h2=10.0, k2=1.0, rout2=0.40,
                     r_shield=0.60, z_dp0=46.0, z_dp1=721.0, r_dp=1.0, z_det=1040.0,
                     det_x=(0.0, 15.2))   # on-axis and a 14.6 mrad off-axis (NOvA-ND-like) position

# backwards-compatible module constants (LBNF-like)
DET_X = np.array(LBNF_LIKE.det_x)
NDET = LBNF_LIKE.ndet


@dataclass(frozen=True)
class Config:
    I: float = 1.0       # horn current / nominal
    hx: float = 0.0      # horn-1 x offset (m)
    dz: float = 0.0      # target z shift (m)

    def vec(self):
        return np.array([self.I, self.hx, self.dz])


def make_copies(hadrons, n_copies=4, seed=7):
    """Fixed per-copy random numbers (decay-position quantile), shape (n_copies, n_hadrons)."""
    rng = np.random.default_rng(seed)
    return rng.random((n_copies, hadrons["n"]))


def transport(h, cfg: Config, u, geo: Geometry = LBNF_LIKE):
    """One copy: return (E_nu, w), each of shape (n_hadrons, n_det).

    w = neutrinos per m^2 at the detector per exit hadron of base weight 1
    (multiply by the hadron's w0 * HP weight to get per-POT flux).
    """
    g = geo
    I, hx, dz = cfg.I, cfg.hx, cfg.dz
    p = h["p"]
    m = np.array([MASS[s] for s in SPECIES])[h["sp"]]
    ctau = np.array([CTAU[s] for s in SPECIES])[h["sp"]]
    br = np.array([BR_MUNU[s] for s in SPECIES])[h["sp"]]
    tx, ty = h["tx"], h["ty"]
    z = h["z0"] + dz
    alive = np.ones(h["n"], bool)

    # horn 1 (axis offset by hx); parabolic horn: integral B dl ~ r, kick ~ r, continuous at r = 0
    x = h["x0"] + tx * (g.z_h1 - z)
    y = h["y0"] + ty * (g.z_h1 - z)
    xr, yr = x - hx, y
    r = np.hypot(xr, yr)
    alive &= r < g.rout1
    tx = np.where(alive, tx - g.k1 * I * xr / p, tx)
    ty = np.where(alive, ty - g.k1 * I * yr / p, ty)
    # horn 2
    x = x + tx * (g.z_h2 - g.z_h1)
    y = y + ty * (g.z_h2 - g.z_h1)
    r = np.hypot(x, y)
    alive &= r < g.r_shield
    kick = (r < g.rout2) & alive
    tx = np.where(kick, tx - g.k2 * I * x / p, tx)
    ty = np.where(kick, ty - g.k2 * I * y / p, ty)

    # decay inside the pipe: truncated exponential, weight = P(decay in pipe)
    gbct = p / m * ctau
    a = np.exp(-(g.z_dp0 - g.z_h2) / gbct)
    b = np.exp(-(g.z_dp1 - g.z_h2) / gbct)
    pdec = a - b
    s = -gbct * np.log(np.clip(a - u * pdec, 1e-300, None))
    zd = g.z_h2 + s
    xd = x + tx * s
    yd = y + ty * s
    ok = alive & (np.hypot(xd, yd) < g.r_dp) & (pdec > 0)

    # two-body decay towards each detector
    det_x = np.asarray(g.det_x)
    E = np.hypot(p, m)
    nrm = np.sqrt(1 + tx ** 2 + ty ** 2)
    ux, uy, uz = tx / nrm, ty / nrm, 1 / nrm
    estar = (m ** 2 - M_MU ** 2) / (2 * m)
    dx = det_x[None, :] - xd[:, None]
    dy = -yd[:, None]
    dzz = (g.z_det - zd)[:, None]
    dist = np.sqrt(dx ** 2 + dy ** 2 + dzz ** 2)
    cos = (dx * ux[:, None] + dy * uy[:, None] + dzz * uz[:, None]) / dist
    enu = (m ** 2 - M_MU ** 2)[:, None] / (2 * (E[:, None] - p[:, None] * cos))
    w = (br * pdec)[:, None] * (enu / estar[:, None]) ** 2 / (4 * np.pi * dist ** 2)
    w = np.where(ok[:, None], w, 0.0)
    return enu, w


def _chunks(h):
    """Yield (slice, sub-sample) pieces so memory stays bounded for large samples."""
    for a in range(0, h["n"], CHUNK):
        sl = slice(a, min(a + CHUNK, h["n"]))
        sub = {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in h.items()}
        sub["n"] = sl.stop - sl.start
        yield sl, sub


def _flat_bins(enu, w):
    """Flat (det, E) bin per neutrino, -1 if outside the histogram or zero weight."""
    ib = np.digitize(enu, E_EDGES) - 1
    good = (ib >= 0) & (ib < NE) & (w > 0)
    flat = np.arange(enu.shape[1])[None, :] * NE + ib
    return np.where(good, flat, -1)


def transport_cache(h, cfg, udec, geo: Geometry = LBNF_LIKE):
    """Per-neutrino record for one configuration, reused for kernels, throws and bootstraps.

    Returns dict(had=int32 hadron index, bin=int32 flat (det, E) bin, w=float64 weight/C):
    one entry per (hadron, copy, detector) that lands in the histogram.
    """
    C = udec.shape[0]
    had, bins, ws = [], [], []
    for c in range(C):
        for sl, hs in _chunks(h):
            enu, w = transport(hs, cfg, udec[c, sl], geo)
            fb = _flat_bins(enu, w)
            ok = fb >= 0
            idx = np.broadcast_to(np.arange(sl.start, sl.stop)[:, None], fb.shape)
            had.append(idx[ok].astype(np.int32))
            bins.append(fb[ok].astype(np.int32))
            ws.append((w[ok] / C))
    return dict(had=np.concatenate(had), bin=np.concatenate(bins), w=np.concatenate(ws),
                ndet=geo.ndet)


def histogram(h, cfg, udec, row, n_rows, weight, geo: Geometry = LBNF_LIKE):
    """Sum over copies of weight * w_det into (n_rows, n_det, nE) and its sum of w^2.

    row    : (n_hadrons,) int row index per hadron (kernel bin, or 0 for a total)
    weight : (n_hadrons,) per-hadron weight (w0, or w0 * HP weight)
    """
    C = udec.shape[0]
    nd = geo.ndet
    tot = np.zeros(n_rows * nd * NE)
    tot2 = np.zeros_like(tot)
    det = np.arange(nd)[None, :]
    for c in range(C):
        for sl, hs in _chunks(h):
            enu, w = transport(hs, cfg, udec[c, sl], geo)
            ib = np.digitize(enu, E_EDGES) - 1
            good = (ib >= 0) & (ib < NE) & (w > 0)
            flat = (row[sl, None] * nd + det) * NE + ib
            wt = (w * weight[sl, None])[good] / C
            tot += np.bincount(flat[good], weights=wt, minlength=tot.size)
            tot2 += np.bincount(flat[good], weights=wt ** 2, minlength=tot.size)
    return tot.reshape(n_rows, nd, NE), tot2.reshape(n_rows, nd, NE)


def direct_flux(h, cfg, udec, hp_weights, geo: Geometry = LBNF_LIKE):
    """Event-by-event flux (n_det, nE): the reference the factorised model must reproduce."""
    f, f2 = histogram(h, cfg, udec, np.zeros(h["n"], int), 1, h["w0"] * hp_weights, geo)
    return f[0], np.sqrt(f2[0])


def direct_shift(h, cfg, cfg0, udec, weight, geo: Geometry = LBNF_LIKE):
    """Phi(cfg) - Phi(cfg0) for the same hadrons and decay draws, with its per-bin
    statistical error.  Common random numbers make the error much smaller than
    that of either flux; what remains is events migrating between bins or
    crossing an aperture edge.
    """
    C = udec.shape[0]
    n = geo.ndet * NE
    d = np.zeros(n); v = np.zeros(n)
    for c, (sl, hs) in ((c, x) for c in range(C) for x in _chunks(h)):
        e1, w1 = transport(hs, cfg, udec[c, sl], geo)
        e0, w0 = transport(hs, cfg0, udec[c, sl], geo)
        b1, b0 = _flat_bins(e1, w1), _flat_bins(e0, w0)
        a1 = w1 * weight[sl, None] / C
        a0 = w0 * weight[sl, None] / C
        same = (b1 == b0) & (b1 >= 0)
        d += np.bincount(b1[same], weights=(a1 - a0)[same], minlength=n)
        v += np.bincount(b1[same], weights=((a1 - a0) ** 2)[same], minlength=n)
        m1 = ~same & (b1 >= 0)
        m0 = ~same & (b0 >= 0)
        d += np.bincount(b1[m1], weights=a1[m1], minlength=n) - np.bincount(b0[m0], weights=a0[m0], minlength=n)
        v += np.bincount(b1[m1], weights=a1[m1] ** 2, minlength=n) + np.bincount(b0[m0], weights=a0[m0] ** 2, minlength=n)
    return d.reshape(geo.ndet, NE), np.sqrt(v).reshape(geo.ndet, NE)
