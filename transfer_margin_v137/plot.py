"""Paired development outcomes. No independent-seed interpretation."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

def load(folder):
    with (folder/"paired.csv").open() as f:
        return {(int(r["i"]),r["method"]):r for r in csv.DictReader(f)}

out=Path("results")
old=load(Path("../transfer_guard_v136/results"))
new=load(out)
ids=[i for fam in ["cnn","transformer","language"] for (i,m),r in old.items()
     if m=="safe" and r["setting"]==fam]
fig,axes=plt.subplots(1,3,figsize=(11,6.2),sharey=True)
styles=[("v136","safe",old,"#2273a6","o"),("v137","safe",new,"#cf5624","D")]
for ax,key,title in zip(axes,["old","new","angle"],["Old accuracy (pp)","New accuracy (pp)","Rotation angle (deg)"]):
    ax.axvline(0,color="#636c76",lw=1)
    if key=="new":
        ax.axvline(-1,color="#a01d38",lw=1,ls="--")
    for j in (5.5,11.5):
        ax.axhline(j,color="#bac8d1",lw=.8)
    y=np.arange(len(ids))
    for k,(name,m,d,c,s) in enumerate(styles):
        v=[float(d[i,m][key]) for i in ids]
        ax.scatter(v,y+(.119 if k else -.119),c=c,label=name,s=28,marker=s,zorder=3)
    ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=12)
    ax.grid(axis="x",color="#e4e9ee",lw=.6)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.spines[:].set_visible(False)
    ax.margins(x=.09)
labels={"cnn":"ResNet","transformer":"DeiT","language":"Qwen"}
axes[0].set_yticks(range(16),[f"{labels[old[i,'safe']['setting']]}  {old[i,'safe']['arm'].upper()}  {old[i,'safe']['order']}" for i in ids])
axes[0].set_ylim(15.65,-.7)
fig.suptitle("Two-task rotation with new training inputs only",x=.17,y=.97,ha="left",fontsize=15,weight="bold")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",ncol=2,frameon=False,bbox_to_anchor=(.99,.98))
fig.text(.17,.036,"Each row averages two plane draws. Changes refer to the unrotated endpoint. Dashed line marks −1 pp.",fontsize=9)
fig.subplots_adjust(top=.84,bottom=.105,left=.17,right=.98,wspace=.17)
fig.savefig(out/"compare.png",dpi=160)
