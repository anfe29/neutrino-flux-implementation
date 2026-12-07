"""Uncertainty breakdown per run, from release files only:  python -I plot_release.py results/joint"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
np.seterr(all="ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hpmorph import beamline as bl, release as rl
from figures import _log_axis

d = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "joint")
rels = [rl.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("release_")]
A = rl.assemble(rels)
ec = np.sqrt(bl.E_EDGES[1:] * bl.E_EDGES[:-1])
runs = [(rel["facility"], n, len(rel["det_x"])) for rel in rels for n in rel["run_names"]]
fig, axs = plt.subplots(1, len(runs), figsize=(4.7 * len(runs), 3.8))
s0 = 0
for ax, (fac, name, nd) in zip(axs, runs):
    k = s0 + np.arange(bl.NE)                     # on-axis block of this run
    nom = A["nominal"][k]
    dens = nom / np.diff(bl.E_EDGES)
    m = (ec >= 0.3) & (ec <= 10) & (dens > 0.01 * dens.max())
    for p, sty in (("nu", "C1-"), ("theta", "C0-"), ("stat", "C2-"), ("interp", "C4:")):
        v = np.sqrt(np.diag(A["parts"][p])[k]) / nom
        ax.plot(ec, np.where(m & (v > 0), v, np.nan), sty, label=p)
    ax.plot(ec, np.where(m, np.sqrt(np.diag(A["C"])[k]) / nom, np.nan), "k-", lw=2, label="total")
    ax.plot(ec, np.where(m, np.abs(A["mean_shift"][k]) / nom, np.nan), "C3--", label="|theta mean shift|")
    _log_axis(ax); ax.set_yscale("log"); ax.set_title(f"{name} on-axis")
    s0 += nd * bl.NE
axs[0].set_ylabel("fractional uncertainty"); axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(d, "joint_breakdown.png"), dpi=130)
print("written", os.path.join(d, "joint_breakdown.png"))
