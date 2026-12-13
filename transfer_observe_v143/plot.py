"""Two separate experimental designs. One observation per model and order-seed pair."""
from pathlib import Path
from statistics import median
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

out=Path("results")
prior=read(Path("../transfer_feedback_v142/results/effects.csv"))
current=read(out/"summary.csv")
kinds=["cnn","transformer","language"]
colors=["#194d7a","#bb4c24","#008372"]
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axes=plt.subplots(1,3,figsize=(12.6,4.0),gridspec_kw=dict(width_ratios=[.94,1,1.08]))
fig.subplots_adjust(left=.056,right=.985,bottom=.25,top=.78,wspace=.38)
fig.text(.022,.918,"How much can the optimizer state tell us?",size=15,weight="bold")
handles=[Line2D([0],[0],marker="o",lw=0,label=name,color=c) for name,c in zip(labels,colors)]
fig.legend(handles=handles,loc="upper right",ncol=3,bbox_to_anchor=(.99,.987),frameon=False,
           columnspacing=1.0,handletextpad=.2)
ax=axes[0]
ax.set_title("A    Feedback after stopping",loc="left",pad=10,fontsize=11)
lags=["1","5","15","30","end"]
for kind,c in zip(kinds,colors):
    ratios=[median(float(r["feedback_ratio"]) for r in prior if r["kind"]==kind and r["lag"]==t) for t in lags]
    ax.plot(lags,ratios,"o-",color=c,lw=1.7,ms=4.2)
ax.set_yscale("log")
ax.set_yticks([.25,.5,1,2,4,8,16],["0.25","0.5","1","2","4","8","16"])
ax.set_ylim(.20,18)
ax.axhline(1,color="#5a6970",linestyle="--",lw=.8)
ax.set_ylabel("Feedback / direct carry")
ax.set_xlabel("Steps after stopping (categorical)")
for i,(ax,target) in enumerate(zip(axes[1:],["global","local"])):
    names=["C","sparseD","sparse","D","exact"]+(["ramp"] if i else [])
    x=np.arange(len(names))
    for col,(kind,c) in enumerate(zip(kinds,colors)):
        values=[float(next(r["error"] for r in current if r["target"]==target and r["kind"]==kind and r["model"]==n)) for n in names]
        ax.scatter(x+(col-1)*.13,values,s=28,color=c,zorder=3)
    ax.set_title(["B    Since task start","C    Latest five rotations"][i],loc="left",pad=10,fontsize=11)
    ax.set_xticks(x,["Sum","Est. D","Est. full","True D","True full"]+(["Ramp"] if i else []),
                  rotation=26,ha="right")
    ax.set_ylim(bottom=0,top=max(1.12,ax.get_ylim()[1]*1.06))
    ax.set_ylabel("Relative vector error")
    ax.axhline(.5,color="#5a6970",linestyle="--",lw=.8)
    ax.axvspan(1.62,2.38,color="#e7edf1",zorder=0)
for ax in axes:
    ax.tick_params(axis="both",which="both",length=0,pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y",which="major",color="#dce5eb",lw=.7)
fig.text(.022,.033,"A   v142 medians. End = 330 vision or 60 language steps.     B–C   v143 means. Shading marks the sparse estimator. True inputs require a reference run.",size=8.5)
fig.savefig(out/"diagnosis.png",dpi=165)
