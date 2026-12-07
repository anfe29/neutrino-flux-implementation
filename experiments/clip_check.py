"""Does clipping negative interpolated kernel bins at zero bias the fold?  (Hold-out: horn-1 x = +1.5 mm.)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, hadprod as hp, kernel as kn, morph as mm, target

h = target.run_target_stage(int(sys.argv[1]) if len(sys.argv) > 1 else 300_000)
udec = bl.make_copies(h, 4)
model = hp.HPModel(hp.make_na61()); W0 = model.weights(h, model.nominal())
row, NR = kn.row_index(h, kn.COARSE); n_nom = kn.hadron_yield(h, row, NR, W0)
grid = mm.Grid([[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]])
T_refs = np.stack([kn.build_kernel(h, bl.Config(*p), udec, row, NR) for p in grid.points])
x = np.array([1.0, 0.0015, 0.0]); c = grid.coeffs(x)
truth = bl.direct_flux(h, bl.Config(*x), udec, W0)[0]
C, R, D, nE = T_refs.shape
raw = mm.vertical(T_refs.reshape(C, R * D, nE), c).reshape(R, D, nE)
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1]); sel = (ec > 6) & (ec < 10)
for name, T in (("clipped at 0", np.clip(raw, 0, None)), ("unclipped", raw)):
    f = kn.fold(T, n_nom)
    print(f"{name:13s} on-axis 6-10 GeV: (fold - direct)/direct = {((f[0] - truth[0]) / truth[0])[sel].mean():+.4f}")
print(f"negative interpolated entries: {(raw < 0).mean():.3%} of row-bins; "
      f"their sum / positive sum (on-axis, 6-10 GeV) = {-raw[:, 0, sel].clip(None, 0).sum() / raw[:, 0, sel].clip(0).sum():.4f}")
