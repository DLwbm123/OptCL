"""Plot paired results without pooling sample counts across streams."""
from pathlib import Path
import csv
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

out=Path(__file__).resolve().parent/"results"


def rows(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def plot():
    data=rows("paired")
    kinds=["cnn","transformer","language"]
    names=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
    colors=["#086A78","#AD572C","#4850A0"]
    fig=plt.figure(figsize=(12.7,7.0),facecolor="white")
    gs=fig.add_gridspec(1,2,width_ratios=(1.05,1.5),left=.10,right=.985,
                        bottom=.167,top=.74,wspace=.42)
    left,right=[fig.add_subplot(gs[0,j]) for j in range(2)]
    fig.text(.02,.93,"Recovering old discrimination while protecting two new boundaries",
             fontsize=17,fontweight="bold",color="#122E43")
    fig.text(.02,.876,"Task-switch summaries   /   3 orders per model   /   Paired development results   /   One terminal rotation",
             fontsize=11,color="#435367")
    left.set_title("Direction vs. held-out old gradient",loc="left",pad=31,fontsize=12,weight="bold")
    signals=["proxy","full","static","shuffled","memory"]
    cos=rows("cosines")
    for i,k in enumerate(kinds):
        for j,s in enumerate(signals):
            x=[float(r["raw"]) for r in cos if r["signal"]==s and r["kind"]==k]
            y=j+.225*(i-1)
            left.plot([min(x),max(x)],[y,y],lw=1.25,c=colors[i],zorder=1)
            left.scatter(x,[y]*3,s=19,c=colors[i],alpha=.5)
            left.scatter([mean(x)],[y],marker="D",s=40,edgecolor="white",lw=.7,
                         c=colors[i],zorder=3,label=names[i] if j==0 else None)
    left.set_yticks(range(5),["New-input\nproxy","Dense\nstatic","Rank-one\nstatic","Sign\ncontrol","Rank-one\ndynamic"])
    left.set_ylim(4.56,-.56)
    left.axvline(0,color="#8997A1",lw=.9)
    left.grid(axis="x",alpha=.18)
    left.set_xlabel("Cosine similarity   ·   diamond = model mean",labelpad=9)
    left.legend(loc="upper left",bbox_to_anchor=(-.28,-.155),ncol=3,frameon=False,
                fontsize=9,handletextpad=.25,columnspacing=.85)
    right.set_title("Dynamic memory vs. ordinary training",loc="left",pad=31,
                   fontsize=12,weight="bold")
    main=sorted((r for r in data if r["arm"]=="memory"),key=lambda r:(kinds.index(r["kind"]),int(r["i"])))
    labels=["Old\nfull","Old\nwithin","New\nfull","New\nwithin","New\ncross"]
    changes=np.array([[float(r["delta_"+k]) for k in ("old","old_within","new","new_within","new_cross")] for r in main])
    mat=np.vstack([changes,changes.mean(axis=0)])
    scale=TwoSlopeNorm(0,vmin=-max(2,-mat.min()),vmax=max(2,mat.max()))
    right.imshow(mat,aspect="auto",cmap="RdBu",norm=scale,interpolation="nearest")
    right.xaxis.tick_top()
    right.set_xticks(range(len(labels)),labels)
    right.set_yticks(range(10),[names[kinds.index(r["kind"])]+"  "+r["order"] for r in main]+["All streams"])
    for j,t in enumerate(right.get_yticklabels()[:9]):
        t.set_color(colors[j//3])
    for (j,k),v in np.ndenumerate(mat):
        ink="white" if abs(scale(v)-.5)>.32 else "#102638"
        right.text(k,j,f"{v:+.2f}" if abs(v)>1.e-6 else "0.00",ha="center",va="center",color=ink,
                   fontsize=10,weight="bold" if j==9 else "normal")
    for y in (2.5,5.5,8.5):
        right.axhline(y,c="white",lw=2.3)
    right.axvline(1.5,c="white",lw=2.3)
    right.set_xlabel("Accuracy change (percentage points)   ·   red = decline",labelpad=9)
    for ax in (left,right):
        ax.tick_params(axis="both",length=0,pad=6,labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(.55,.039,"Cross compares the true label with every out-of-task competitor.",
             color="#435367",fontsize=9)
    fig.savefig(out/"boundaries.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot()
