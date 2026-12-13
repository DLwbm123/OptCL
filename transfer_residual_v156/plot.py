"""Paired gain and loss, including relative performance against the two-goal reference."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


out=Path(__file__).resolve().parent/"results"


def data(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def draw():
    models=["cnn","transformer","language"]
    colors=["#006D73","#B35325","#5C56A1"]
    names=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
    items=data("paired")
    main=sorted((r for r in items if r["arm"]=="residual"),
                key=lambda r:(models.index(r["kind"]),int(r["order"])))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13.5,6.4),gridspec_kw=dict(width_ratios=(1.4,1.)),facecolor="white")
    fig.subplots_adjust(left=.14,right=.965,top=.76,bottom=.185,wspace=.27)
    fig.text(.03,.916,"Accuracy trade-offs across nine paired streams",color="#14304B",weight="bold",size=19)
    fig.text(.03,.853,"One-sided correction  /  Task-switch summaries  /  Development splits only",
        color="#5F6873",size=11)
    ax.set_title("Old and new tasks vs. ordinary training",loc="left",pad=16,size=13,weight="bold")
    color_old,color_new="#006D73","#DA8758"
    y=np.arange(9)
    for j,(label,k,c) in enumerate([("Old task","old",color_old),("New task","new",color_new)]):
        ax.barh(y-.16+j*.32,[float(r["delta_"+k]) for r in main],height=.29,
                color=c,label=label)
    ax.scatter([float(r["delta_avg"]) for r in main],y,s=41,c="#15283B",marker="D",
               edgecolors="white",linewidths=.75,zorder=4,label="Equal-weight mean")
    ax.set_yticks(y,[names[models.index(r["kind"])]+"  "+r["order"] for r in main])
    ax.set_ylim(8.6,-.6)
    ax.legend(loc="upper center",bbox_to_anchor=(.43,-.16),ncol=3,frameon=False,fontsize=9)
    ax.set_xlabel("Accuracy change (percentage points)",labelpad=10)
    bx.set_title("Mean gain vs. two-target reference",loc="left",pad=16,size=13,weight="bold")
    base={r["i"]:float(r["delta_avg"]) for r in items if r["arm"]=="maximin"}
    dif=[float(r["delta_avg"])-base[r["i"]] for r in main]
    bx.hlines(y,0,dif,colors=[colors[i//3] for i in y],lw=2.)
    for i,c in enumerate(colors):
        bx.scatter(dif[3*i:3*i+3],y[3*i:3*i+3],s=55,c=c,zorder=3,label=names[i])
    bx.set_ylim(ax.get_ylim())
    bx.set_yticks(y,[r["order"] for r in main])
    bx.set_xlabel("Difference in equal-weight mean (points)",labelpad=10)
    bx.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3,frameon=False,fontsize=9,
              columnspacing=1,handletextpad=.32)
    for area in (ax,bx):
        area.axvline(0,c="#8999A4",lw=.9)
        area.grid(axis="x",color="#CAD5DA",alpha=.5)
        area.set_axisbelow(True)
        area.tick_params(length=0,pad=7)
        for n in (2.5,5.5):
            area.axhline(n,c="#D0D7DA",lw=.8)
        for s in area.spines.values():
            s.set_visible(False)
        low,high=area.get_xlim()
        area.set_xlim(min(-.1,low),max(.1,high))
    fig.savefig(out/"paired.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw()
