"""Render paired changes and accepted angles directly from validated CSVs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

out=Path("results")
def load(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

rows=load("paired")
turns=load("turns")
groups=[("online","In training + last","#d95122","D"),
        ("early","Before last","#037c86","o"),
        ("end","Last only","#644fa5","s")]
labels={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
ids=[1,4,2,5,3,6]
Y=np.arange(len(ids))
fig,axs=plt.subplots(1,3,figsize=(12.6,5.4),gridspec_kw={"width_ratios":[1,1,1.13]})
for ax,k,title in zip(axs[:2],["delta_old","delta_new"],["Old accuracy change (pp)","New accuracy change (pp)"]):
    ax.axvline(0,color="#556780",lw=1)
    if k=="delta_new":
        ax.axvline(-1,color="#c43030",ls="--",lw=1.2)
    for j,(key,name,c,m) in enumerate(groups):
        v=[float(next(r[k] for r in rows if int(r["i"])==i and r["method"]==key)) for i in ids]
        ax.scatter(v,Y+(j-1)*.205,c=c,marker=m,s=39,label=name,zorder=3)
    ax.set_ylim(5.5,-.5)
    ax.set_yticks(Y)
    ax.grid(axis="x",color="#e2e5ea",lw=.7)
    ax.set_title(title,loc="left",weight="bold",fontsize=11,pad=13)
    ax.margins(x=.12)
    for y in (1.5,3.5):
        ax.axhline(y,color="#c1cfdb",lw=1)
axs[0].set_yticklabels([next(f"{labels[r['kind']]}   {r['order']}" for r in rows if int(r["i"])==i) for i in ids])
axs[1].set_yticklabels([])
ax=axs[-1]
turn=np.array([[float(next(t["angle"] for t in turns if int(t["i"])==i and
                int(t["tick"])==tick and t["arm"]=="online")) for tick in range(1,7)] for i in ids])
idx=np.searchsorted([0,1.25,2.5,5,10],turn)
ax.imshow(idx,cmap=ListedColormap(["#f1f3f7","#c7ece9","#80d1c7","#208988","#034d58"]),
          vmin=0,vmax=4,aspect="auto")
for (i,j),v in np.ndenumerate(turn):
    ax.text(j,i,f"{v:g}°",ha="center",va="center",fontsize=10,
            color="white" if idx[i,j]>=3 else "#21384d")
ax.set_xticks(range(6),[f"{k}/6" for k in range(1,7)])
ax.set_yticks([])
ax.set_title("Accepted angle by training fraction",loc="left",weight="bold",fontsize=11,pad=13)
for a in axs:
    a.tick_params(length=0,labelsize=9,pad=6)
    a.spines[:].set_visible(False)
fig.subplots_adjust(top=.78,left=.147,bottom=.155,right=.982,wspace=.18)
fig.text(.016,.916,"Two-task matrix rotation",size=17,weight="bold")
fig.legend(*axs[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.99),frameon=False,ncol=3)
fig.text(.147,.04,"Paired changes from Adam / AdamW. Dashed line marks −1 pp. Zero degrees means the proposed rotation was rejected.",fontsize=9)
fig.savefig(out/"online.png",dpi=145)
