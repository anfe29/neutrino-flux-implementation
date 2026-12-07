"""Figure for the reconstructed-energy degeneracy test (results/reco)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "reco", "results.json")))
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
CFG = {"TE": ("true energy (reference)", "#257de0"), "RC": ("reco, response right", "#f47230"),
       "RW": ("reco, response wrong, fixed", "#00b894"), "RWP": ("reco, response wrong, 4 params free", "#f2a600"),
       "RWX": ("reco, + unmodelled component, params free", "#6a4ce2")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
S = D["scan"]
Ns = sorted({int(k.split("|")[1]) for k in S})


def series(expo, cfg, key, sub=None):
    out = []
    for N in Ns:
        e = S.get(f"{expo}|{N}|{cfg}")
        if e is None:
            out.append(np.nan); continue
        v = e[key] if sub is None else e[key][sub]
        out.append(v)
    return np.array(out, float)


fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
for cfg, (lab, col) in CFG.items():
    for expo, ls, mk in (("1e+08", "-", "o"), ("1e+06", ":", "s")):
        kw = dict(color=col, ls=ls, marker=mk, lw=2 if ls == "-" else 1.3, ms=5 if ls == "-" else 3.5,
                  label=lab if expo == "1e+08" else None)
        ax[0].plot(Ns, series(expo, cfg, "FD_true_pull"), **kw)
        if cfg != "TE":
            ax[1].plot(Ns, series(expo, cfg, "FD_reco_pull"), **kw)
            ax[2].plot(Ns, 100 * series(expo, cfg, "prism", "bias_hybrid"), **kw)
            ax[2].plot(Ns, 100 * series(expo, cfg, "prism", "bias"), color=col, ls=ls, lw=0.8, alpha=0.5)
        if cfg in ("RW", "RWX"):
            ax[3].plot(Ns, series(expo, cfg, "nd_excess_z"), **kw)
titles = ["FD TRUE flux 1-5 GeV: pull", "FD RECO event rate 1-5 GeV: pull",
          "PRISM data-driven FD reco rate: bias (%)", "detection: near-detector chi2 excess (median z)"]
for a, t in zip(ax, titles):
    a.set_title(t, loc="left", fontsize=9.5, color=TXT)
    a.set_xscale("log"); a.set_xticks(Ns); a.set_xticklabels(Ns); a.minorticks_off()
    a.set_xlabel("off-axis positions N (flat POT)")
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
for a in ax[:2]:
    a.axhspan(-1, 1, color="#f3f3f3", zorder=0)
ax[2].text(1.6, -1.25, " thick: correction from fitted model\n faint: from nominal model", fontsize=7.5,
           color=TXT2, va="bottom")
ax[3].axhline(3, color="#0aac23", lw=1, ls=":")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=8.5)
fig.text(0.5, -0.04, "solid: 1e8 events; dotted: 1e6.  Thin-target data, sigma(E) block and nu-e candle in every fit; Asimov.",
         ha="center", color=TXT2, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "reco", "reco_degeneracy.png"), dpi=150, bbox_inches="tight")
print("ok")
