"""Closure: nature = the model itself at a random field point and random beam offsets.
If the fit is correct, pulls are N(0,1) at every exposure."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, field as fd, flux_models as fm, globalfit as gf, target

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
lib = fd.make_thin_library()
hyper, _, _ = fd.fit_hyper(lib)
L = fd.prior_sqrt(hyper)
FDg = bl.Geometry(name="FD", z_det=1.3e6, det_x=(0.0,))
GRID = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
SC = np.array([np.hypot(0.005, 0.003), np.hypot(0.001, 0.0003), np.hypot(0.005, 0.001)])
h = target.run_target_stage(N, seed=1); u = bl.make_copies(h, 2, seed=7); anc = fm.beam_ancestry(h)
ND = fm.BeamFlux("ND", bl.LBNF_LIKE, h, u, anc, [1, 0, 0], SC, GRID)
FD = fm.BeamFlux("FD", FDg, h, u, anc, [1, 0, 0], SC, GRID)
model = gf.GlobalModel(L, {"LBNF": 3})
rng = np.random.default_rng(3)
p_true = np.zeros(model.npar); p_true[:fd.N_FIELD] = 0.7 * rng.standard_normal(fd.N_FIELD); p_true[-3:] = [0.5, -0.8, 0.6]
d_true, t_true = model.split(p_true)
EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
phi0 = ND.value(np.zeros(fd.N_FIELD), np.zeros(3))
dens = phi0.reshape(7, -1) / np.diff(bl.E_EDGES)
mask = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
y_true = ND.value(d_true, t_true["LBNF"])[mask]
fsel = np.zeros(FD.nb, bool); fsel[:] = (EC >= 1) & (EC <= 5)
tg = gf.Target("FD 1-5", "sum", FD, fsel, "LBNF", truth=np.array([FD.value(d_true, t_true["LBNF"])[fsel].sum()]))
thin = [gf.Dataset(t.name, "thin", t, t.M @ d_true, t.C) for t in lib if t.in_fit]   # closure: thin truth = model
for expo in (1e4, 1e6, 1e8):
    phi = y_true
    C = np.diag(phi ** 2 / (expo * phi / phi.sum())) + np.outer(0.02 * phi, 0.02 * phi) + np.diag((0.005 * phi) ** 2)
    ds = thin + [gf.Dataset("ND", "flux", ND, phi, C, mask=mask, group="LBNF")]
    for tr in ("linear", "exact"):
        t1 = time.time()
        res = gf.fit(model, ds, tr, max_iter=25)
        m, c = gf.predict(model, res, tg, linear=(tr == "linear"))
        print(f"{expo:.0e} {tr:6s} it {res.iters:2d} ({time.time()-t1:.1f}s) chi2/bin ND {res.chi2['ND'][0]/res.chi2['ND'][1]:.3f}  "
              f"FD pull {(m[0]-tg.truth[0])/np.sqrt(c[0,0]):+.2f}  rel bias {m[0]/tg.truth[0]-1:+.4f} sd {np.sqrt(c[0,0])/tg.truth[0]:.4f}  "
              f"|p-p_true| field {np.linalg.norm(res.p[:fd.N_FIELD]-p_true[:fd.N_FIELD])/np.sqrt(fd.N_FIELD):.2f} theta {np.round(res.p[-3:]-p_true[-3:],2)}")
