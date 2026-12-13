"""Per-stream real outcomes, rotation frequency and cost."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

out=Path("results")
def read(name):
    with (out/(name+".csv")).open() as f:
        return {(int(r["i"]),r["arm"]):r for r in csv.DictReader(f)}

rows,steps,costs=map(read,["paired","steps","costs"])
arms=[("step","Protected","#09766f","D"),("free","No new-task constraint","#cc5b20","o"),
      ("random","Random preference","#6c6cb0","s")]
order=[1,4,2,5,3,6]
names=dict(cnn="ResNet-18",transformer="DeiT-Tiny",language="Qwen LoRA")
labels=[names[rows[i,"step"]["kind"]]+"   "+rows[i,"step"]["order"] for i in order]
fig,axs=plt.subplots(1,4,figsize=(13,5.4),gridspec_kw={"width_ratios":[1.35,1.35,1,.8]})
for j,(ax,key,title) in enumerate(zip(axs,["delta_old","delta_new","share","relative"],
             ["Old accuracy (pp)","New accuracy (pp)","Planes turned (%)","Time / base"])):
    ax.set_ylim(5.5,-.5)
    ax.set_title(title,loc="left",pad=13,size=11,weight="bold")
    if j<=1:
        ax.axvline(0,color="#6c7f89",lw=1)
        if j==1:
            ax.axvline(-1,color="#ba3b3b",lw=1.15,ls="--")
    if j==3:
        ax.axvline(1,color="#6c7f89",lw=1)
    source=[rows,rows,steps,costs][j]
    for k,(arm,name,color,marker) in enumerate(arms):
        v=[float(source[i,arm][key])*(100 if j==2 else 1) for i in order]
        ax.scatter(v,np.arange(6)+(k-1)*.205,c=color,marker=marker,s=36,label=name,zorder=4)
    ax.set_yticks(range(6),labels if not j else [""]*6)
    ax.tick_params(length=0,labelsize=9,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",color="#dae4eb",lw=.65)
    ax.margins(x=.12)
    for y in (1.5,3.5):
        ax.axhline(y,color="#c1cfdb",lw=1)
fig.subplots_adjust(top=.78,bottom=.165,left=.139,right=.98,wspace=.16)
fig.text(.013,.91,"Per-step rotation",size=17,weight="bold")
fig.legend(*axs[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.975),frameon=False,ncol=3)
fig.text(.139,.047,"Changes from paired Adam / AdamW. Dashed line marks −1 pp. Timing covers task two on a shared GPU.",size=9)
fig.savefig(out/"step.png",dpi=140)
