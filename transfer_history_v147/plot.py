"""Show proxy movement and both tasks on the same nine paired streams."""
from pathlib import Path
from statistics import mean
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path("results")
with (out/"paired.csv").open() as f:
    pairs=list(csv.DictReader(f))

kinds=["cnn","transformer","language"]
colors=["#194d7a","#bb4c24","#008372"]
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
arms=["history","scrambled","current","instant","radial"]
names=["History","Scrambled","Increment","Zero horizon","Radial"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axs=plt.subplots(1,3,figsize=(12.8,4.45))
fig.subplots_adjust(left=.092,right=.983,bottom=.22,top=.765,wspace=.235)
fig.text(.022,.916,"Can the first task’s displacement guide the next one?",size=14.3,weight="bold")
handles=[Line2D([0],[0],marker="o",lw=0,label=name,color=c) for name,c in zip(labels,colors)]
fig.legend(handles=handles,loc="upper right",ncol=3,bbox_to_anchor=(.99,.987),frameon=False,
           columnspacing=1.0,handletextpad=.2)
for idx,(key,title) in enumerate(zip(("ratio","delta_old","delta_new"),
                        ("A    Reversal of task 1","B    Old accuracy","C    New accuracy"))):
    ax=axs[idx]
    ax.set_title(title,loc="left",pad=11,fontsize=11)
    ax.axhspan(-.47,.47,color="#edf2f5",zorder=0)
    ax.axvline(0,color="#879197",lw=1.)
    if idx==2:
        ax.axvline(-1,color="#bb4c24",lw=.9,ls="--")
    for j,a in enumerate(arms):
        r=[p for p in pairs if p["arm"]==a]
        def value(p):
            return float(p[key]) if idx else (float(p[key])-1.)*100
        for k,(kind,c) in enumerate(zip(kinds,colors)):
            vals=[value(p) for p in r if p["kind"]==kind]
            ax.scatter(vals,j+(k-1)*.205+np.arange(-1,2)*.055,s=24,color=c,alpha=.92,edgecolor="white",lw=.5,zorder=3)
        ax.scatter([mean(value(p) for p in r)],[j],s=51,color="#122637",marker="D",edgecolor="white",lw=.85,zorder=4)
    ax.set_yticks(range(5),names if idx==0 else [])
    ax.set_ylim(4.55,-.55)
    ax.set_xlabel("Change in reversal (%)" if idx==0 else "Change vs. Adam / AdamW (pp)",labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dce5eb",lw=.7)
    ax.tick_params(axis="both",length=0,pad=4)
fig.text(.022,.036,"A   Lower means less movement against the first task’s learned direction.    B–C   Higher is better. Dashed line = −1 pp.    Diamonds average all nine paired runs.",size=8.5)
fig.savefig(out/"history.png",dpi=160)
