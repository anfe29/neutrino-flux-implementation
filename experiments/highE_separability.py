"""Is the on-axis 6-10 GeV excess a separability (row-width) effect?  Nominal configuration only."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, hadprod as hp, kernel as kn, target

h = target.run_target_stage(int(sys.argv[1]) if len(sys.argv) > 1 else 300_000)
udec = bl.make_copies(h, 4)
model = hp.HPModel(hp.make_na61()); W0 = model.weights(h, model.nominal())
direct = bl.direct_flux(h, bl.Config(), udec, W0)[0]
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
for lo, hi in ((0.5, 2), (2, 4), (4, 6), (6, 10)):
    sel = (ec > lo) & (ec < hi)
    out = []
    for name, b in (("coarse", kn.COARSE), ("2x", kn.refine(kn.COARSE, 2)), ("4x", kn.refine(kn.COARSE, 4))):
        rw, nr = kn.row_index(h, b)
        res, err = kn.fold_residual(h, bl.Config(), udec, rw, nr, W0)
        out.append(f"{name} {(res[0][sel].sum() / direct[0][sel].sum()):+.4f}")
    print(f"on-axis {lo}-{hi} GeV  (fold - direct)/direct: " + ", ".join(out))
