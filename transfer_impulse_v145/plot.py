"""One matched intervention per training stream. Medians, not a sample of windows."""
from pathlib import Path
from statistics import median
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

out=Path("results")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


rows=read("history")
ctrl=read("controls")
colors=["#164e74","#b14e21","#078577"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axs=plt.subplots(1,3,figsize=(12.8,4.25))
fig.subplots_adjust(left=.064,right=.98,bottom=.255,top=.77,wspace=.335)
fig.text(.023,.917,"What survives one rotation?",size=15,weight="bold")
lags=["0","1","5","15","30","end"]
for ax,key,title,yl in zip(axs[:2],("length","cosine"),
        ("A    Size relative to the plan","B    Alignment with the plan"),
        ("Observed norm / planned norm","Cosine similarity")):
    for c,a,label,m in zip(colors,("joint","write","lump"),("Joint","Weight only","All at once"),("o","^","s")):
        y=[median(float(r[key]) for r in rows if r["lag"]==l and r["arm"]==a) for l in lags]
        ax.plot(lags,y,lw=1.7,ms=4.,marker=m,label=label,color=c)
    ax.set_title(title,loc="left",pad=10,fontsize=11)
    ax.set_ylabel(yl)
    ax.set_xlabel("Steps since the decision")
    ax.axvline(2,color="#7a8a96",lw=.8,ls="--",zorder=-1)
axs[0].set_yscale("log")
axs[1].set_ylim(min(-.08,axs[1].get_ylim()[0]),1.055)
axs[0].axhline(1,color="#7a8a96",lw=.8,ls="--",zorder=-1)
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper right",ncol=3,bbox_to_anchor=(.987,.987),frameon=False)
ax=axs[2]
cases=["zero","shared","fp32","live"]
for i in range(1,10):
    obs=[float(next(r["error"] for r in ctrl if r["i"]==str(i) and r["case"]==name)) for name in cases]
    ax.plot(range(4),obs,lw=.8,marker=".",ms=4,color="#acb8bf",alpha=.85)
overall=[median(float(r["error"]) for r in ctrl if r["case"]==name) for name in cases]
ax.plot(range(4),overall,lw=2.,marker="o",ms=4.8,color=colors[0])
ax.set_title("C    Joint after five steps",loc="left",pad=10,fontsize=11)
ax.set_yscale("log")
ax.set_xticks(range(4),["Zero input","Shared g","FP32","Standard"],rotation=18,ha="right")
ax.set_ylabel("Error relative to the plan")
for ax in axs:
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce5eb",lw=.7)
    ax.tick_params(axis="both",which="both",length=0,pad=4)
fig.text(.022,.035,"A–B   Nine-stream medians. End = 330 vision or 60 language steps.      C   Gray lines pair each run. Blue shows medians. All references use the same initial action.",size=8.5)
fig.savefig(out/"impulse.png",dpi=165)
