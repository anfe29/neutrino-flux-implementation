"""Locate the residual absolute far-detector bias: model-sample seed x (with / without NuMI) x (with / without thin data)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
np.seterr(all="ignore")
from hpmorph import beamline as bl, field as fd, flux_models as fm, globalfit as gf, target

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000
lib = fd.make_thin_library(); hyper, _, _ = fd.fit_hyper(lib); L = fd.prior_sqrt(hyper)
FDg = bl.Geometry(name="FD", z_det=1.3e6, det_x=(0.0,))
GRID = [[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]]
SC = np.array([np.hypot(0.005, 0.003), np.hypot(0.001, 0.0003), np.hypot(0.005, 0.001)])
TH = {"LBNF": np.array([0.997, -0.0006, 0.003]), "NuMI": np.array([1.004, 0.0008, -0.004])}
EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
z = np.zeros(fd.N_FIELD)

VARIANT = sys.argv[2] if len(sys.argv) > 2 else "full"
def nature(k):
    h = target.run_target_stage(2 * N, seed=101 + 1000 * k); u = bl.make_copies(h, 2, seed=107 + 1000 * k)
    w = h["w0"] * (1.0 if VARIANT == "base-nominal" else np.exp(fd.nature_lnW(fm.beam_ancestry(h))))
    th = TH["LBNF"] if VARIANT == "full" else np.array([1.0, 0, 0])
    Gn = fm.cache_to_G(bl.transport_cache(h, bl.Config(*th), u), h["n"], 7 * bl.NE)
    Gf = fm.cache_to_G(bl.transport_cache(h, bl.Config(*th), u, FDg), h["n"], bl.NE)
    h2 = target.run_target_stage(int(1.5 * N), seed=121 + 1000 * k, length=1.2); u2 = bl.make_copies(h2, 2, seed=109 + 1000 * k)
    w2 = h2["w0"] * np.exp(fd.nature_lnW(fm.beam_ancestry(h2)))
    Gu = fm.cache_to_G(bl.transport_cache(h2, bl.Config(*TH["NuMI"]), u2, bl.NUMI_LIKE), h2["n"], 2 * bl.NE)
    A = lambda G, ww: G.multiply(ww[None, :]).tocsr()
    return dict(ND=(Gn @ w, A(Gn, w)), FD=(Gf @ w, A(Gf, w)), NU=(Gu @ w2, A(Gu, w2)))

NAT = nature(0)
print("variant:", VARIANT)
for mseed in (1, 2):
    h = target.run_target_stage(N, seed=mseed); u = bl.make_copies(h, 2, seed=6 + mseed); anc = fm.beam_ancestry(h)
    ND = fm.BeamFlux("ND", bl.LBNF_LIKE, h, u, anc, [1, 0, 0], SC, GRID)
    FDf = fm.BeamFlux("FD", FDg, h, u, anc, [1, 0, 0], SC, GRID)
    h2 = target.run_target_stage(int(0.75 * N), seed=20 + mseed, length=1.2); u2 = bl.make_copies(h2, 2, seed=8 + mseed)
    NU = fm.BeamFlux("NU", bl.NUMI_LIKE, h2, u2, fm.beam_ancestry(h2), [1, 0, 0], SC, GRID)
    model = gf.GlobalModel(L, {"LBNF": 3, "NuMI": 3, "norm:ND": 1, "norm:NU": 1})
    def mask_of(o):
        phi = o.value(z, np.zeros(3)); dens = phi.reshape(o.ndet, -1) / np.diff(bl.E_EDGES)
        return ((((EC >= 0.3) & (EC <= 10))[None, :]) & (dens > 0.01 * dens.max(1, keepdims=True))).ravel()
    MCMODE = os.environ.get("MCMODE", "full")
    def ds_of(name, o, key, grp):
        m = mask_of(o); phi = NAT[key][0][m]
        C = np.diag(phi ** 2 / (1e8 * phi / phi.sum())) + np.diag((0.005 * phi) ** 2)
        An = NAT[key][1][np.flatnonzero(m)]
        Cmc = o.mc_cov(mask=m) + (An @ An.T).toarray()
        if MCMODE == "diag":
            Cmc = np.diag(np.diag(Cmc))
        elif MCMODE == "none":
            Cmc = np.zeros_like(Cmc)
        return gf.Dataset(name, "flux", o, phi, C, mask=m, group=grp, C_mc=Cmc, norm=0.02)
    fsel = (EC >= 1) & (EC <= 5)
    Af = NAT["FD"][1][np.flatnonzero(fsel)]
    vmc = float(np.asarray(FDf.mc_cov(mask=fsel)).sum() + np.asarray((Af @ Af.T).toarray()).sum())
    tg = gf.Target("FD", "sum", FDf, fsel, "LBNF", truth=np.array([NAT["FD"][0][fsel].sum()]), C_mc=np.array([[vmc]]))
    thin = [gf.Dataset(t.name, "thin", t, t.truth, t.C) for t in lib if t.in_fit]
    for lab, ds in (("ND only", [ds_of("ND", ND, "ND", "LBNF")]),):
        res = gf.fit(model, ds, "exact", max_iter=20)
        m_, c_ = gf.predict(model, res, tg)
        d_, t_ = model.split(res.p)
        f_fit0 = FDf.value(d_, np.zeros(3))[fsel].sum(); f_fit = FDf.value(d_, t_["LBNF"])[fsel].sum()
        nd_fit = ND.value(d_, t_["LBNF"])[ds[0].mask]; nd0 = ND.value(z, np.zeros(3))[ds[0].mask]
        print(f"   chi2/bin {res.chi2['ND'][0]/res.chi2['ND'][1]:.2f}  theta(sigma) {np.round(t_['LBNF'],2)}  |u| rms {np.sqrt(np.mean(res.p[:fd.N_FIELD]**2)):.3f}  "
              f"FD(fit delta, theta=0)/truth-1 {f_fit0/tg.truth[0]-1:+.4f}  FD(fit)/truth-1 {f_fit/tg.truth[0]-1:+.4f}  "
              f"ND fit/data-1 sum {nd_fit.sum()/ds[0].y.sum()-1:+.4f}  ND(delta=0)/data-1 sum {nd0.sum()/ds[0].y.sum()-1:+.4f}  "
              f"on-axis ND fit/data-1 {nd_fit[:int(ds[0].mask[:bl.NE].sum())].sum()/ds[0].y[:int(ds[0].mask[:bl.NE].sum())].sum()-1:+.4f}")
        print(f"model seed {mseed} {lab:17s} FD pull {(m_[0]-tg.truth[0])/np.sqrt(c_[0,0]):+.2f}  rel bias {m_[0]/tg.truth[0]-1:+.4f}  "
              f"sd {np.sqrt(c_[0,0])/tg.truth[0]:.4f} (MC part {np.sqrt(vmc)/tg.truth[0]:.4f})  "
              f"model FD at delta=0 vs truth {FDf.value(z, np.zeros(3))[fsel].sum()/tg.truth[0]-1:+.4f}")
