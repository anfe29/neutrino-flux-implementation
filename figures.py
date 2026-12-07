"""Figures for the method note.  Importable by validate.py, or run standalone:

    python -I figures.py [N_PER_SPECIES]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

np.seterr(all="ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from hpmorph import beamline as bl  # noqa: E402

EC = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _log_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$E_\nu$ (GeV)")


def _masked(y, m):
    return np.where(m, y, np.nan)   # gaps where the bin is not used, never a joining line


def holdout_plot(F_nom, truth, preds, mask, x, path, dets=(0, 2, 4)):
    styles = ["C0--", "C2-", "C1:", "C3-."]
    fig, axs = plt.subplots(1, len(dets), figsize=(4.6 * len(dets), 3.8))
    for ax, d in zip(axs, dets):
        m = mask[d]
        ax.plot(EC, _masked(truth[d] / F_nom[d], m), "k-", lw=2.2, label="direct re-tracking")
        for (name, p), sty in zip(preds.items(), styles):
            ax.plot(EC, _masked(p[d] / F_nom[d], m), sty, lw=1.3, label=name)
        ax.axhline(1, color="0.75", lw=0.8)
        _log_axis(ax)
        ax.set_title(f"{bl.DET_X[d]:.0f} m off-axis")
    axs[0].set_ylabel("flux / nominal")
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Hold-out configuration: horn current x{x[0]:.3f}, horn-1 x {1e3 * x[1]:+.1f} mm, "
                 f"target z {1e3 * x[2]:+.1f} mm")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def coverage_plot(f0, sd_na, sd_full, f_truth, mask, path, dets=(0, 4)):
    fig, axs = plt.subplots(1, len(dets), figsize=(5.2 * len(dets), 3.8))
    for ax, d in zip(axs, dets):
        m = mask[d]
        ax.plot(EC, _masked(sd_na[d] / f0[d], m), "C0-", label="NA61 throws only")
        ax.plot(EC, _masked(sd_full[d] / f0[d], m), "C1-", label="NA61 + uncovered parameters")
        ax.plot(EC, _masked(np.abs(f_truth[d] - f0[d]) / f0[d], m), "k:", label="|pseudo-truth − nominal|")
        _log_axis(ax)
        ax.set_ylim(0, None)
        ax.set_title(f"{bl.DET_X[d]:.0f} m off-axis")
    axs[0].set_ylabel("fractional flux uncertainty")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(n_per_species=300_000):
    from hpmorph import hadprod as hp, kernel as kn, morph as mm, target

    os.makedirs(OUT, exist_ok=True)
    h = target.run_target_stage(n_per_species)
    udec = bl.make_copies(h, 4)
    model = hp.HPModel(hp.make_na61())
    W0 = model.weights(h, model.nominal())
    row, NR = kn.row_index(h, kn.COARSE)
    n_nom = kn.hadron_yield(h, row, NR, W0)
    grid = mm.Grid([[0.97, 1.0, 1.03], [-0.003, 0.0, 0.003], [-0.03, 0.0, 0.03]])
    built = [kn.build_kernel(h, bl.Config(*p), udec, row, NR, return_neff=True) for p in grid.points]
    T_refs = np.stack([b[0] for b in built])
    neff = np.stack([b[1] for b in built]).min(0)
    F_refs = np.stack([bl.direct_flux(h, bl.Config(*p), udec, W0)[0] for p in grid.points])
    inom = 13
    F_nom = F_refs[inom]
    dens = F_nom / np.diff(bl.E_EDGES)
    mask = ((EC >= 0.3) & (EC <= 10))[None, :] & (dens > 0.01 * dens.max(1, keepdims=True))

    x = np.array([1.0, 0.0015, 0.0])   # half the grid step in horn-1 offset: an even-symmetric effect
    truth = bl.direct_flux(h, bl.Config(*x), udec, W0)[0]
    c = grid.coeffs(x)
    lin = F_nom.copy()
    for k, (ip, im, dl) in enumerate([(22, 4, 0.03), (16, 10, 0.003), (14, 12, 0.03)]):
        lin += (F_refs[ip] - F_refs[im]) / 2 * (x[k] - grid.points[inom][k]) / dl
    preds = {
        "kernel hybrid morph": kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "hybrid", neff=neff), n_nom),
        "kernel vertical": kn.fold(mm.morph_kernel(T_refs, c, bl.U_EDGES, "vertical"), n_nom),
        "total-flux moment morph": np.clip(mm.moment_morph(F_refs, c, bl.U_EDGES)[0], 0, None),
        "linear ±1σ": lin,
    }
    holdout_plot(F_nom, truth, preds, mask, x, os.path.join(OUT, "holdout_ratio.png"))

    T_nom = T_refs[inom]
    f0 = kn.fold(T_nom, n_nom)
    rng = np.random.default_rng(500)
    fold = lambda pt: kn.fold(T_nom, kn.hadron_yield(h, row, NR, model.weights(h, pt)))
    sd_full = np.stack([fold(model.throw(rng)) for _ in range(300)]).std(0)
    sd_na = np.stack([fold(model.throw(rng, uncovered=False)) for _ in range(300)]).std(0)
    f_truth = kn.fold(T_nom, kn.hadron_yield(h, row, NR, hp.truth_weights(h)))
    coverage_plot(f0, sd_na, sd_full, f_truth, mask, os.path.join(OUT, "hp_coverage.png"))
    print("figures written to", OUT)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300_000)
