"""Accuracy of the beam-configuration response (kernel correction) against direct re-tracking, base weights."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, field as fd, flux_models as fm, kernel as kn, target
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
GRID = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
SC = np.array([np.hypot(0.005, 0.003), np.hypot(0.001, 0.0003), np.hypot(0.005, 0.001)])
h = target.run_target_stage(N, seed=1); u = bl.make_copies(h, 2, seed=7); anc = fm.beam_ancestry(h)
EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
for binning, lab in ((kn.COARSE, "coarse rows"), (kn.refine(kn.COARSE, 2), "2x rows"), (kn.refine(kn.COARSE, 4), "4x rows")):
    ND = fm.BeamFlux("ND", bl.LBNF_LIKE, h, u, anc, [1, 0, 0], SC, GRID, binning=binning)
    z = np.zeros(fd.N_FIELD)
    phi0 = ND.value(z, np.zeros(3))
    dens = phi0.reshape(7, -1) / np.diff(bl.E_EDGES)
    m = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
    for t in ([-0.51, -0.57, 0.59], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
        t = np.array(t, float)
        direct, e = bl.direct_shift(h, bl.Config(*ND.theta(t)), bl.Config(1, 0, 0), u, h["w0"])
        model = ND.value(z, t) - phi0
        r = (model - direct.ravel())[m]
        print(f"{lab:11s} t={t}: shift rms {np.sqrt(np.mean((direct.ravel()[m]/phi0[m])**2)):.4f}  "
              f"model-direct rms {np.sqrt(np.mean((r/phi0[m])**2)):.4f}  chi2/bin vs shift stat err {np.mean((r/e.ravel()[m])**2):.2f}")
