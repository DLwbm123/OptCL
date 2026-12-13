"""Display every paired final contrast, keeping model families visible."""
from pathlib import Path
from statistics import mean
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


out=Path("results")
pairs=read("paired")
hist=read("history")
kinds=["cnn","transformer","language"]
colors=["#194d7a","#bb4c24","#008372"]
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
arms=["joint","write","now","teacher","step"]
names=["Joint","Weight only","Zero horizon","Teacher","Step"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axes=plt.subplots(1,3,figsize=(12.7,4.4),gridspec_kw=dict(width_ratios=[1.12,1.12,1.]))
fig.subplots_adjust(left=.092,right=.98,bottom=.22,top=.765,wspace=.36)
fig.text(.022,.917,"Rotating a matrix update and its future momentum",size=14.3,weight="bold")
handles=[Line2D([0],[0],marker="o",lw=0,label=name,color=c) for name,c in zip(labels,colors)]
fig.legend(handles=handles,loc="upper right",ncol=3,bbox_to_anchor=(.99,.987),frameon=False,
           columnspacing=1.0,handletextpad=.2)
for idx,(field,title) in enumerate(zip(("delta_old","delta_new"),("A    Old task","B    New task"))):
    ax=axes[idx]
    ax.set_title(title,loc="left",pad=11,fontsize=11)
    ax.axhspan(-.47,.47,color="#eef2f6",zorder=0)
    ax.axvline(0,color="#879197",lw=1.)
    if idx:
        ax.axvline(-1,color="#bb4c24",lw=.9,ls="--")
    for j,a in enumerate(arms):
        r=[v for v in pairs if v["arm"]==a]
        for k,(kind,c) in enumerate(zip(kinds,colors)):
            points=[float(v[field]) for v in r if v["kind"]==kind]
            ax.scatter(points,j+(k-1)*.195+np.arange(-1,2)*.046,s=20,color=c,alpha=.89,edgecolor="white",lw=.4,zorder=3)
        ax.scatter([mean(float(v[field]) for v in r)],[j],s=52,color="#122637",marker="D",edgecolor="white",lw=.85,zorder=4)
    ax.set_yticks(range(5),names if idx==0 else [])
    ax.set_ylim(4.55,-.55)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Change vs. Adam / AdamW (pp)",labelpad=6)
ax=axes[2]
ax.set_title("C    Joint at task end",loc="left",pad=11,fontsize=11)
for kind,c in zip(kinds,colors):
    r=[p for p in hist if p["kind"]==kind and p["arm"]=="joint" and p["third"]=="3"]
    ax.scatter([float(x["propagation"]) for x in r],[float(x["feedback_ratio"]) for x in r],
               s=46,color=c,alpha=.88,edgecolor="white",lw=.7,zorder=3)
ax.set_ylabel("Feedback / propagated correction",labelpad=5)
ax.set_xlabel("Propagated / immediate correction",labelpad=6)
ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
for i,ax in enumerate(axes):
    ax.tick_params(axis="both",length=0,pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if i<2 else "both",color="#dce5eb",lw=.7)
fig.text(.022,.035,"A–B   Dots show all nine paired development runs. Diamonds mark means. Dashed line = −1 pp.     C   Ratios of vector norms, one point per run.",size=8.5)
fig.savefig(out/"phase.png",dpi=160)
