"""Disaggregate the six branches and the same-gradient terminal readout."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path("results")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


summary=read("summary")
arms=["full","prefix","feedback","weight","shift"]
names=["Full","First third","Feedback","Weight only","Shifted"]
colors=["#164e74","#b14e21","#078577"]
kinds=["cnn","transformer","language"]
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axs=plt.subplots(1,3,figsize=(12.7,4.15))
fig.subplots_adjust(left=.095,right=.985,bottom=.24,top=.755,wspace=.36)
fig.text(.022,.91,"Withdrawing the accumulated rotation",size=14.8,weight="bold")
legend=[Line2D([0],[0],marker="o",lw=0,label=name,color=c) for name,c in zip(labels,colors)]
fig.legend(handles=legend,loc="upper right",ncol=3,bbox_to_anchor=(.99,.982),frameon=False,
           columnspacing=1.,handletextpad=.2)
for i,(ax,title) in enumerate(zip(axs[:2],("A    Old task","B    New task"))):
    key=["delta_old","delta_new"][i]
    ax.axhspan(1.53,2.47,color="#edf2f5",zorder=0)
    ax.axvline(0,color="#879197",lw=1.)
    if i:
        ax.axvline(-1,color="#b14e21",lw=.9,ls="--")
    for j,a in enumerate(arms):
        for n,kind in enumerate(kinds+["all"]):
            delta=float(next(r[key] for r in summary if r["arm"]==a and r["kind"]==kind))
            main=kind=="all"
            ax.scatter([delta],[j if main else j+(n-1)*.22],marker="D" if main else "o",
             s=57 if main else 39,color="#102c3e" if main else colors[n],ec="white",lw=.8,zorder=4 if main else 3)
    ax.set_yticks(range(len(names)),names if i==0 else [])
    ax.set_ylim(4.55,-.55)
    ax.set_xlabel("Change vs. Adam / AdamW (pp)",labelpad=7)
    ax.set_title(title,loc="left",pad=10,fontsize=11)
ax=axs[2]
ax.axvline(0,color="#879197",lw=1.)
ax.axhline(0,color="#879197",lw=1.)
for n,kind in enumerate(kinds):
    row=next(r for r in summary if r["kind"]==kind and r["arm"]=="full")
    x,y=float(row["feedback_new"]),float(row["feedback_old"])
    u,v=float(row["delta_new"]),float(row["delta_old"])
    ax.scatter([x],[y],facecolors="white",edgecolors=colors[n],s=49,lw=1.5,zorder=3)
    ax.scatter([u],[v],c=colors[n],s=48,edgecolors="white",lw=.5,zorder=3)
    ax.plot([x,u],[y,v],lw=1.5,c=colors[n])
ax.set_xlabel("New task change (pp)",labelpad=7)
ax.set_ylabel("Old task change (pp)")
ax.set_title("C    Full vs. terminal withdrawal",loc="left",pad=10,fontsize=11)
for i,ax in enumerate(axs):
    ax.set_axisbelow(True)
    ax.grid(axis="x" if i<2 else "both",color="#dce5eb",lw=.7)
    ax.tick_params(axis="both",which="both",length=0,pad=4)
fig.text(.022,.043,"A–B   Model means (three runs each). Diamonds pool nine paired contrasts. Dashed line = −1 pp.    C   Filled = trained weights. Open = remove the direct correction.",size=8.45)
fig.savefig(out/"release.png",dpi=165)
