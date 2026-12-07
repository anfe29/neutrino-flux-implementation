"""Diagnostic: why does kernel moment morphing trail vertical interpolation within tolerances?

Variants compared at the same hold-out points as validate.py T2:
  moment            moment morph every kernel row
  moment, Neff>=k   moment morph only rows with >= k effective entries in every reference, vertical otherwise
  vertical          bin-by-bin Lagrange interpolation
Also: wide horn-current scan with 5 grid nodes and piecewise-quadratic coefficients.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, hadprod as hp, kernel as kn, morph as mm, target

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
h = target.run_target_stage(N)
udec = bl.make_copies(h, 4)
model = hp.HPModel(hp.make_na61())
W0 = model.weights(h, model.nominal())
row, NR = kn.row_index(h, kn.COARSE)
n_nom = kn.hadron_yield(h, row, NR, W0)
NOM = bl.Config()
grid = mm.Grid([[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]])


def kernel_and_neff(cfg):
    H, H2 = bl.histogram(h, cfg, udec, row, NR, h["w0"])
    n0 = kn.hadron_yield(h, row, NR)
    T = np.where(n0[:, None, None] > 0, H / n0[:, None, None], 0.0)
    neff = H.sum(-1) ** 2 / np.where(H2.sum(-1) > 0, H2.sum(-1), np.inf)   # (rows, det)
    return T, neff


refs = [kernel_and_neff(bl.Config(*p)) for p in grid.points]
T_refs = np.stack([r[0] for r in refs]); NEFF = np.stack([r[1] for r in refs]).min(0)
F_nom, _ = bl.direct_flux(h, NOM, udec, W0)
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
dens = F_nom / np.diff(bl.E_EDGES)
MASK = ((ec >= 0.3) & (ec <= 10))[None, :] & (dens > 0.01 * dens.max(1, keepdims=True))
E_ref = np.stack([bl.direct_shift(h, bl.Config(*p), NOM, udec, h["w0"] * W0)[1] for p in grid.points])


def morph_hybrid(Trefs, c, neff, kmin):
    return mm.morph_kernel(Trefs, c, bl.U_EDGES, "hybrid", neff=neff, min_neff=kmin)


rng = np.random.default_rng(11)
lo, hi = grid.points.min(0), grid.points.max(0)
pts = lo + (hi - lo) * rng.random((12, 3))
pts = np.vstack([pts, [[1.0, 0.0015, 0.0], [1.0, 0.0, -0.015]]])
variants = {"moment": None, "moment, Neff>=100": 100, "moment, Neff>=1000": 1000, "vertical": "v"}
chis = {k: [] for k in variants}
for x in pts:
    d, e = bl.direct_shift(h, bl.Config(*x), NOM, udec, h["w0"] * W0)
    truth = F_nom + d
    c = grid.coeffs(x)
    var = np.tensordot(c ** 2, E_ref ** 2, axes=(0, 0))
    for k, v in variants.items():
        if v == "v":
            Tm = mm.morph_kernel(T_refs, c, bl.U_EDGES, "vertical")
        elif v is None:
            Tm = mm.morph_kernel(T_refs, c, bl.U_EDGES, "moment")
        else:
            Tm = morph_hybrid(T_refs, c, NEFF, v)
        res = kn.fold(Tm, n_nom) - truth
        chis[k].append(np.mean((res ** 2 / (e ** 2 + var))[MASK & (e > 0)]))
print(f"N per species {N}; rows x det with Neff>=100: {(NEFF >= 100).mean():.2f}, >=1000: {(NEFF >= 1000).mean():.2f}")
flux_share = lambda kmin: float((kn.fold(np.where((NEFF >= kmin)[..., None], T_refs[13], 0), n_nom)[MASK]).sum() / kn.fold(T_refs[13], n_nom)[MASK].sum())
print(f"flux share in rows with Neff>=100: {flux_share(100):.2f}, >=1000: {flux_share(1000):.2f}")
for k in variants:
    print(f"  tolerance hold-outs  {k:20s} chi2/ndf median {np.median(chis[k]):.2f}  worst {np.max(chis[k]):.2f}")

# wide horn-current scan: 3 nodes (quadratic) vs 5 nodes (piecewise quadratic on the nearest 3)
piecewise_coeffs = mm.piecewise_coeffs_1d

for nodes in ([0.8, 1.0, 1.2], [0.8, 0.9, 1.0, 1.1, 1.2]):
    kr = [kernel_and_neff(bl.Config(I=I)) for I in nodes]
    Tw = np.stack([r[0] for r in kr]); NEw = np.stack([r[1] for r in kr]).min(0)
    Ew = np.stack([bl.direct_shift(h, bl.Config(I=I), NOM, udec, h["w0"] * W0)[1] for I in nodes])
    out = []
    for I in (0.85, 0.95, 1.05, 1.15):
        d, e = bl.direct_shift(h, bl.Config(I=I), NOM, udec, h["w0"] * W0)
        truth = F_nom + d
        c = piecewise_coeffs(nodes, I)
        var = np.tensordot(c ** 2, Ew ** 2, axes=(0, 0))
        r = {}
        for name, Tm in (("moment", mm.morph_kernel(Tw, c, bl.U_EDGES, "moment")),
                         ("moment, Neff>=1000", morph_hybrid(Tw, c, NEw, 1000)),
                         ("vertical", mm.morph_kernel(Tw, c, bl.U_EDGES, "vertical"))):
            res = kn.fold(Tm, n_nom) - truth
            r[name] = np.mean((res ** 2 / (e ** 2 + var))[MASK & (e > 0)])
        out.append((I, r))
    print(f"  wide scan, {len(nodes)} nodes: " + "; ".join(
        f"I={I:.2f} " + ", ".join(f"{k} {v:.2f}" for k, v in r.items()) for I, r in out))
