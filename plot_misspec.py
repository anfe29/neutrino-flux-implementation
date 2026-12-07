"""Figures for the hadron-production misspecification test (results/misspec, results/misspec_remedies)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "misspec", "results.json")))
REM_PATH = os.path.join(HERE, "results", "misspec_remedies", "results.json")
REM = json.load(open(REM_PATH)) if os.path.exists(REM_PATH) else None
OUT = os.path.join(HERE, "results", "misspec")

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = {1: "#84b9f3", 4: "#257de0", 16: "#0e3d7e"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

CASES = {"A": "A  normalisation (NA61 120 GeV)", "B": "B  local x_F-p_T bump (NA61 120)",
         "D": "D  x_F tilt (NA49 158 GeV)", "E": "E  extra scaling violation (nature)",
         "F": "F  unmeasured phase space (nature)"}
SIZES = D["config"]["sizes"]


def ev(case, k, cfg, expo, N):
    key = f"{'A' if k == 0 else case}|{k}|{cfg}|{expo}|{N}"
    return D["scan"][key]


def thin_excess(case, k, cfg="XC"):
    a = D["thin_only"][f"{'A' if k == 0 else case}|{k}|{cfg}"]["FD_pull"]
    return a - D["thin_only"][f"A|0|{cfg}"]["FD_pull"]


# ---------------------------------------------------------------- figure 1: damage and detection vs size
fig, ax = plt.subplots(2, 5, figsize=(15, 6.2), sharex=True)
for j, case in enumerate(CASES):
    for N in (1, 4, 16):
        pe = [ev(case, k, "XC", "1e+08", N)["FD_pull_excess"] for k in SIZES]
        gz = [ev(case, k, "XC", "1e+08", N)["z"]["global"] for k in SIZES]
        ax[0, j].plot(SIZES, pe, "-o", color=BLUES[N], lw=2, ms=5, label=f"thin + ND, {N} position{'s' if N > 1 else ''}")
        ax[1, j].plot(SIZES, gz, "-o", color=BLUES[N], lw=2, ms=5)
    ax[0, j].plot(SIZES, [thin_excess(case, k) for k in SIZES], "--", color=TXT2, lw=1.5, label="thin-target data only")
    ax[0, j].axhline(1, color=STATUS["critical"], lw=1, ls=":")
    ax[1, j].axhline(3, color=STATUS["good"], lw=1, ls=":")
    ax[0, j].set_title(CASES[case], fontsize=9.5, color=TXT, loc="left")
    for a in ax[:, j]:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    ax[1, j].set_xlabel("size k (quoted sigma; E, F: k x 2.5%)")
    ax[0, j].set_ylim(-1.6, 2.6)
    ax[1, j].set_ylim(-0.2, 6)
ax[0, 0].set_ylabel("FD 1-5 GeV flux: pull added\nby the misspecification")
ax[1, 0].set_ylabel("detection: global median z\n(Bonferroni over all tests)")
ax[0, 0].text(SIZES[-1], 1.05, "1 sigma bias", color=STATUS["critical"], ha="right", va="bottom", fontsize=8)
ax[1, 0].text(SIZES[-1], 3.1, "3 sigma detection", color=STATUS["good"], ha="right", va="bottom", fontsize=8)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Hadron-production misspecification at 1e8 events (sigma(E) block + nu-e candle, robust treatment, Asimov)",
             y=1.045, fontsize=11, color=TXT)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "misspec_damage_detection.png"), dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- figure 2: silent-bias map
NL = D["config"]["N_list"]
rows = [(c, k) for c in CASES for k in SIZES if k > 0]
cols = [(e, N) for e in ("1e+06", "1e+08") for N in NL]
fig, axs = plt.subplots(1, 2, figsize=(12, 7.5), gridspec_kw=dict(wspace=0.35))
for a, cfg in zip(axs, ("XC", "XC+hyper")):
    for i, (c, k) in enumerate(rows):
        for j, (e, N) in enumerate(cols):
            r = ev(c, k, cfg, e, N)
            p, z = r["FD_pull_excess"], r["z"]["global"]
            if abs(p) < 1 and z < 3:
                col, lab = "#f3f3f3", ""
            elif abs(p) < 1:
                col, lab = "#cfeed4", "D"
            elif z >= 3:
                col, lab = STATUS["warning"], "DB"
            elif z >= 2:
                col, lab = STATUS["serious"], "MB"
            else:
                col, lab = STATUS["critical"], "SB"
            a.add_patch(plt.Rectangle((j, i), 0.94, 0.9, color=col))
            a.text(j + 0.47, i + 0.45, f"{p:+.1f}\n{lab}" if lab else f"{p:+.1f}", ha="center", va="center", fontsize=6.5,
                   color=TXT)
    a.set_xlim(0, len(cols)); a.set_ylim(len(rows), 0)
    a.set_xticks(np.arange(len(cols)) + 0.47)
    a.set_xticklabels([f"N={N}\n{e.replace('+0', '')}" for e, N in cols], fontsize=7)
    a.set_yticks(np.arange(len(rows)) + 0.45)
    a.set_yticklabels([f"{c} k={k}" for c, k in rows], fontsize=8)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title({"XC": "hyperparameters fixed (fitted on clean data)",
                 "XC+hyper": "hyperparameters refitted on the corrupted data"}[cfg], fontsize=9.5, loc="left", color=TXT)
from matplotlib.patches import Patch  # noqa: E402
leg = [Patch(color="#f3f3f3", label="no damage (|pull| < 1), not flagged"),
       Patch(color="#cfeed4", label="D  flagged (z >= 3), no damage"),
       Patch(color=STATUS["warning"], label="DB  damage, flagged (z >= 3)"),
       Patch(color=STATUS["serious"], label="MB  damage, marginal (2 <= z < 3)"),
       Patch(color=STATUS["critical"], label="SB  SILENT damage (z < 2)")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Silent-bias map: FD 1-5 GeV pull added by the misspecification (cell value) and whether any diagnostic flags it",
             fontsize=10.5, color=TXT)
fig.savefig(os.path.join(OUT, "misspec_silent_map.png"), dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- figure 3: remedies
if REM:
    rnames = {"R0": "none", "R1": "PDG scale factor", "R2": "hierarchical errors (ML)", "R3": "drop if LOO z>3",
              "R4": "all norm errors x2", "R5": "candle 1% norm"}
    Ns = sorted({int(k.split("|")[2]) for k in REM["asimov"]})
    fig, axs = plt.subplots(1, len(Ns), figsize=(6 * len(Ns), 3.8), sharey=True, squeeze=False)
    labels = ["A k=3", "A k=5", "B k=3", "B k=5"]
    for a, N in zip(axs[0], Ns):
        x = np.arange(len(labels))
        w = 0.13
        for i, rm in enumerate(rnames):
            vals = [REM["asimov"][f"{l[0]}|{l[-1]}|{N}|{rm}"]["pull_excess"] for l in labels]
            a.bar(x + (i - 2.5) * w, vals, w * 0.88, color=CAT[i], label=rnames[rm])
        a.axhline(0, color=TXT2, lw=0.8)
        a.axhline(1, color=STATUS["critical"], lw=1, ls=":")
        a.set_xticks(x); a.set_xticklabels(labels)
        a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
        a.set_title(f"{N} positions, 1e8", loc="left", fontsize=9.5, color=TXT)
    axs[0, 0].set_ylabel("FD 1-5 GeV pull added\n(after the remedy)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "misspec_remedies.png"), dpi=150, bbox_inches="tight")
print("ok")
