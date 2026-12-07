"""Do energy-smoothed responses remove the spurious beam-parameter constraints?  (closure fit, 9 beam parameters)"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamconfig as bc, beamline as bl, field as fd, flux_models as fm, globalfit as gf, target

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
lib = fd.make_thin_library(); hyper, _, _ = fd.fit_hyper(lib); L = fd.prior_sqrt(hyper)
h = target.run_target_stage(N, seed=1); u = bl.make_copies(h, 2, seed=7); anc = fm.beam_ancestry(h)
g = bl.LBNF_LIKE
G0 = bc.nominal_G(h, u, g); PHI0 = G0 @ h["w0"]
dens = PHI0.reshape(7, -1) / np.diff(bl.E_EDGES)
mask = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
rng = np.random.default_rng(2027); t_true = rng.standard_normal(bc.P)
u_test = bl.make_copies(h, 2, seed=4242)
d_true, _ = bc.shift(h, t_true, u_test, g, h["w0"])
y = (PHI0 + d_true)[mask]
A = G0.multiply(h["w0"][None, :]).tocsr()[np.flatnonzero(mask)]
Cmc = 2 * (A @ A.T).toarray()
ss = bc.snowstorm(h, g, h["w0"], K=K)
pm = bc.pm_sigma(h, u, g, h["w0"])
variants = {"ss_quadratic": (ss["beta"], ss["var_quad"]),
            "ss_quadratic smoothed": bc.smooth(ss["beta"], ss["var_quad"], 7),
            "pm_linear": (pm["beta_lin"], pm["var_lin"]),
            "pm_linear smoothed": bc.smooth(pm["beta_lin"], pm["var_lin"], 7)}
model = gf.GlobalModel(L, {"beam": bc.P, "norm:ND": 1})
Y = [3, 5, 8]
for name, (beta, rv) in variants.items():
    obj = bc.ResponseFlux("ND", g, h, anc, G0, beta, rv)
    C = np.diag(y ** 2 / (1e8 * y / y.sum())) + np.diag((0.005 * y) ** 2)
    ds = [gf.Dataset(t.name, "thin", t, 0 * t.truth, t.C) for t in lib if t.in_fit] + \
         [gf.Dataset("ND", "flux", obj, y, C, mask=mask, group="beam", C_mc=Cmc, norm=0.02)]
    a, n = model.off["beam"]
    starts = [np.zeros(model.npar)]
    for v in (1.5, 3.0):
        q = np.zeros(model.npar); q[[a + i for i in Y]] = v; starts.append(q)
    res = gf.fit_multistart(model, ds, "exact", starts, max_iter=25)
    Jt = np.zeros((n, model.npar)); Jt[:, a:a + n] = np.eye(n)
    cov = res.post_cov_of(Jt)
    best = min(((float((lambda d_: d_ @ np.linalg.solve(cov, d_))(np.where(np.isin(np.arange(n), Y), sg, 1) * res.p[a:a + n] - t_true)), sg)
                for sg in (1, -1)))
    tf = np.where(np.isin(np.arange(n), Y), best[1], 1) * res.p[a:a + n]
    print(f"{name:24s} beam chi2 {best[0]:6.1f}/9 | fitted " + " ".join(f"{x:+.1f}" for x in tf)
          + " | sd " + " ".join(f"{x:.2f}" for x in np.sqrt(np.diag(cov))))
print("true                                        " + " ".join(f"{x:+.1f}" for x in t_true))
