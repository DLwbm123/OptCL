"""Nine paired streams. Columns show the probe criterion and independent endpoints."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parent/"results"
with (out/"summary.csv").open() as f:
    full = {(r["when"], r["arm"]): r for r in csv.DictReader(f) if r["kind"] == "all"}

arms = ["pilot", "directed", "random", "half"]
colors = ["#617184", "#007b69", "#89689d", "#cf6539"]
names = ["Original", "Risk-directed", "Random", "Half angle"]
times = ["now", "five", "end"]

mpl.rcParams.update({"font.size": 9, "axes.spines.right":False, "axes.spines.top":False,
                     "axes.spines.left":False, "axes.spines.bottom":False,
                     "axes.titleweight":"bold", "axes.labelcolor":"#293c4d",
                     "axes.titlecolor":"#152c40", "text.color":"#142f42",
                     "xtick.color":"#324c61", "ytick.color":"#324c61"})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
fig.subplots_adjust(left=.065, right=.986, bottom=.215, top=.72, wspace=.32)
fig.text(.022, .91, "One rotation, two tasks", fontsize=16, weight="bold")
fig.text(.022, .84, "Two separate cuts per stream  /  Three orders × three models  /  Development data", color="#495f75", size=9.5)
legend = [Line2D([0],[0],marker="o",lw=0,label=name,color=c) for name,c in zip(names,colors)]
fig.legend(handles=legend, loc="upper right", ncol=4, frameon=False, columnspacing=1.,
           handletextpad=.25, bbox_to_anchor=(.99,.976))
for panel in ax:
    panel.grid(axis="y", color="#dfe6ea", lw=.65)
    panel.set_axisbelow(True)
    panel.tick_params(length=0, pad=6)
    panel.yaxis.set_major_locator(MaxNLocator(nbins=5))
for j, arm in enumerate(arms):
    vals = [100*float(full["now",arm][key+"_risk"]) for key in ("risk","check","new")]
    ax[0].bar(np.arange(3)+(j-1.5)*.19, vals, color=colors[j], width=.17)
ax[0].set_title("A    Immediate margin risk", loc="left", pad=10)
ax[0].set_ylabel("Mean risk score × 100")
ax[0].set_xticks(range(3), ["Probe", "Held out", "New dev"])
ax[0].set_ylim(bottom=0)
for panel, key, title in zip(ax[1:], ("delta_old", "delta_new"), ("B    Old accuracy", "C    New accuracy")):
    panel.set_title(title, loc="left", pad=10)
    panel.axhline(0, color="#617184", lw=1.)
    for j, arm in enumerate(arms):
        values = [float(full[time,arm][key]) for time in times]
        panel.plot(np.arange(3), values, marker="o", ms=5.3, color=colors[j],
                   markeredgecolor="white", markeredgewidth=.55, lw=2.1 if j==1 else 1.35, zorder=5 if j==1 else 3)
    panel.set_xticks(range(3), ["After step", "5 steps later", "End"])
    panel.set_xlim(-.16, 2.16)
    panel.set_ylabel("Change vs. unmodified training (pp)")
fig.text(.022,.055,"Each line shows the mean of nine paired changes. Risk bounds the fraction of positive margins that fall to zero or below.", color="#40566d",size=9)
fig.savefig(out/"comparison.png", dpi=170)
