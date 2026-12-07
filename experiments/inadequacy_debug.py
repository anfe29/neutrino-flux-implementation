"""Which part of 'nature' can the model not represent?  Fit ND at 1e8 events, predict FD 1-5 GeV.
  a) nature hadron model, SAME MC sample, nominal beam        -> field discretisation only
  b) a) + true beam offsets                                    -> + beam-configuration response
  c) nature from an INDEPENDENT sample, nominal beam           -> + MC statistics
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, field as fd, flux_models as fm, globalfit as gf, target

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
lib = fd.make_thin_library()
hyper, _, _ = fd.fit_hyper(lib)
FDg = bl.Geometry(name="FD", z_det=1.3e6, det_x=(0.0,))
GRID = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
SC = np.array([np.hypot(0.005, 0.003), np.hypot(0.001, 0.0003), np.hypot(0.005, 0.001)])
h = target.run_target_stage(N, seed=1); u = bl.make_copies(h, 2, seed=7); anc = fm.beam_ancestry(h)
ND = fm.BeamFlux("ND", bl.LBNF_LIKE, h, u, anc, [1, 0, 0], SC, GRID)
FD = fm.BeamFlux("FD", FDg, h, u, anc, [1, 0, 0], SC, GRID)
EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
phi0 = ND.value(np.zeros(fd.N_FIELD), np.zeros(3))
dens = phi0.reshape(7, -1) / np.diff(bl.E_EDGES)
mask = ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
fsel = (EC >= 1) & (EC <= 5)
wn = h["w0"] * np.exp(fd.nature_lnW(anc))
th_true = np.array([0.997, -0.0006, 0.003])
hn = target.run_target_stage(2 * N, seed=101); un = bl.make_copies(hn, 2, seed=107); an = fm.beam_ancestry(hn)
wnn = hn["w0"] * np.exp(fd.nature_lnW(an))
cases = {
    "a) same sample, nominal beam": (ND.G @ wn, FD.G @ wn, None),
    "b) same sample, true beam": (fm.cache_to_G(bl.transport_cache(h, bl.Config(*th_true), u), h["n"], ND.nb) @ wn,
                                  fm.cache_to_G(bl.transport_cache(h, bl.Config(*th_true), u, FDg), h["n"], FD.nb) @ wn, None),
    "c) independent sample, nominal": (fm.cache_to_G(bl.transport_cache(hn, bl.Config(), un), hn["n"], ND.nb) @ wnn,
                                       fm.cache_to_G(bl.transport_cache(hn, bl.Config(), un, FDg), hn["n"], FD.nb) @ wnn, "mc"),
}
# MC covariance for case c: bootstrap of both samples
rng = np.random.default_rng(1)
def boot(G, w, n, k=60):
    return np.array([G @ (w * rng.poisson(1.0, n)) for _ in range(k)])
Gn = fm.cache_to_G(bl.transport_cache(hn, bl.Config(), un), hn["n"], ND.nb)
Cmc_boot = np.cov(boot(ND.G, ND.weights(np.zeros(fd.N_FIELD)), h["n"])[:, mask], rowvar=False) + \
           np.cov(boot(Gn, wnn, hn["n"])[:, mask], rowvar=False)
Cmc_exact = ND.mc_cov(mask=mask) + fm.sample_mc_cov(Gn, wnn, mask)
print("rank of 60-replica bootstrap covariance:", np.linalg.matrix_rank(Cmc_boot), "of", int(mask.sum()),
      "| exact:", np.linalg.matrix_rank(Cmc_exact))

for hv_name, hv in (("fitted prior", hyper), ("+ nugget 0.05", fd.Hyper(**{**hyper.__dict__, "nugget": 0.05}))):
    model = gf.GlobalModel(fd.prior_sqrt(hv), {"LBNF": 3})
    thin = [gf.Dataset(t.name, "thin", t, t.truth, t.C) for t in lib if t.in_fit]
    for cname, (ynd, yfd, mc) in cases.items():
        phi = ynd[mask]
        C = np.diag(phi ** 2 / (1e8 * phi / phi.sum())) + np.outer(0.02 * phi, 0.02 * phi) + np.diag((0.005 * phi) ** 2)
        ds = thin + [gf.Dataset("ND", "flux", ND, phi, C, mask=mask, group="LBNF", C_mc=Cmc_exact if mc else ND.mc_cov(mask=mask))]
        tg = gf.Target("FD", "sum", FD, fsel, "LBNF", truth=np.array([yfd[fsel].sum()]))
        res = gf.fit(model, ds, "exact", max_iter=25)
        m, c = gf.predict(model, res, tg)
        print(f"{hv_name:14s} {cname:32s} it {res.iters:2d} chi2/bin ND {res.chi2['ND'][0]/res.chi2['ND'][1]:7.2f}  "
              f"FD pull {(m[0]-tg.truth[0])/np.sqrt(c[0,0]):+7.2f} rel bias {m[0]/tg.truth[0]-1:+.4f} sd {np.sqrt(c[0,0])/tg.truth[0]:.4f}")
