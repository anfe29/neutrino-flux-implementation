"""Run-plan scan figure from results/runplan/results.json:  python -I plot_runplan.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "runplan")
R = json.load(open(os.path.join(d, "results.json")))
NL, EX = R["config"]["N_list"], R["config"]["exposures"]
col = {"F": "#C2410C", "X": "#0F766E", "XC": "#2563EB"}
lab = {"F": "flux only", "X": "+ σ(E) block", "XC": "+ σ(E) + standard candle"}
ls = {EX[0]: "--", EX[-1]: "-"}
g = lambda e, n, v: R["scan"][f"{e:.0e}|{n}|{v}"]

fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
ax = axs[0, 0]
for v in ("F", "X", "XC"):
    for e in EX:
        ax.plot(NL, [abs(g(e, n, v)["FD 1-5 GeV"]["pull"]) for n in NL], "o" + ls[e], color=col[v],
                label=f"{lab[v]}, {e:.0e}")
ax.axhline(1, color="0.4", lw=0.8, ls=":"); ax.set_ylabel("|far-detector 1-5 GeV bias| / sd"); ax.set_title("far-detector flux")
ax.legend(frameon=False, fontsize=7.5)
ax = axs[0, 1]
for v in ("F", "X", "XC"):
    for e in EX:
        ax.plot(NL, [g(e, n, v)["xsec shape error"] for n in NL], "o" + ls[e], color=col[v])
ax.set_ylabel("σ(E) shape error (rms, 0.5-8 GeV)"); ax.set_title("flux / cross-section separation"); ax.set_yscale("log")
ax = axs[1, 0]
for e in EX:
    ax.plot(NL, [g(e, n, "X")["prism_stat_noise_median"] for n in NL], "o" + ls[e], color="#0F766E",
            label=f"ND statistical noise through coefficients, {e:.0e}")
ax.plot(NL, [g(EX[-1], n, "X")["prism_match_rms_over_peak"] for n in NL], "s-", color="#6B7280",
        label="mismatch the flux model must correct")
ax.set_yscale("log"); ax.set_ylabel("relative to far-detector flux"); ax.set_title("PRISM linear combination (unoscillated)")
ax.legend(frameon=False, fontsize=7.5)
ax = axs[1, 1]
for v in ("F", "X", "XC"):
    for e in EX:
        ax.plot(NL, [g(e, n, v)["FD 1-5 GeV"]["sd_over_thin_only"] for n in NL], "o" + ls[e], color=col[v])
ax.axhline(1, color="0.4", lw=0.8, ls=":"); ax.set_ylabel("far-detector sd / thin-target-only sd")
ax.set_title("what the near detector adds"); ax.set_ylim(0.6, 1.1)
for a in axs.ravel():
    a.set_xlabel("number of near-detector positions (flat run plan)")
    a.set_xticks(NL)
fig.tight_layout()
fig.savefig(os.path.join(d, "runplan_scan.png"), dpi=130)
print("written")
