"""Exposure-scan figure from results/global/results.json:  python -I plot_global.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "global")
R = json.load(open(os.path.join(d, "results.json")))
ex = R["config"]["exposures"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, tname in zip(axs[:2], ("FD 1-5 GeV", "FD/ND 1-5 GeV")):
    for tr, sty in (("linear", "C3o-"), ("exact", "C0s-"), ("robust", "C2^-")):
        ax.plot(ex, [abs(R["S4"][f"beam|{e:.0e}|{tr}"]["targets"][tname]["pull"]) for e in ex], sty, label=tr)
    ax.axhline(1, color="0.6", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("events per near-detector dataset"); ax.set_ylabel("|bias| / predicted sd"); ax.set_title(f"bias: {tname}")
axs[0].legend(frameon=False, fontsize=9, loc="lower right")
for tname, col in (("FD 1-5 GeV", "C0"), ("FD/ND 1-5 GeV", "C1"), ("ATM nu_mu vert", "C2")):
    for tr, ls in (("exact", "-"), ("robust", "--")):
        axs[2].plot(ex, [R["S4"][f"beam+atm|{e:.0e}|{tr}"]["targets"][tname]["rel_sd"] for e in ex], color=col, ls=ls,
                    label=f"{tname}, {tr}")
axs[2].set_xscale("log"); axs[2].set_yscale("log"); axs[2].set_xlabel("events per near-detector dataset")
axs[2].set_ylabel("predicted relative sd"); axs[2].set_title("precision (beam + atmospheric data)")
axs[2].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout(); fig.savefig(os.path.join(d, "exposure_scan.png"), dpi=130, bbox_inches="tight")
print("written")
