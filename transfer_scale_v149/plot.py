from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent/"results"
with (out/"summary.csv").open() as f:
    data={(r["arm"], r["kind"]): r for r in csv.DictReader(f)}

arms = ["step", "matched", "cumulative", "full", "mass", "shape", "random"]
names = ["One step", "Distance matched", "Cumulative (10°)", "Full teacher", "Group mass", "Within groups", "Random signs"]
kinds = ["cnn", "transformer", "language"]
colors = ["#216397", "#b55029", "#13806d"]
labels = ["ResNet-18", "DeiT-Tiny", "Qwen LoRA"]
y = np.array([0,1,2,3.65,4.65,5.65,6.65])
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig, axs = plt.subplots(1,3,figsize=(12,5.4))
fig.subplots_adjust(left=.15, right=.978, bottom=.195, top=.77, wspace=.23)
fig.text(.025,.917,"Does a useful direction survive a smaller update?",size=14,weight="bold")
fig.text(.025,.85,"Same checkpoints  /  Nine streams  /  Upper three rows compare update scales, lower four share one distance",color="#495f75")
legend=[Line2D([0],[0],marker="o",color=c,lw=0,label=n) for n,c in zip(labels,colors)]
legend.append(Line2D([0],[0],marker="|",color="#182c3f",lw=0,markersize=9,markeredgewidth=2.5,label="Mean"))
fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.99,.986),ncol=4,
           columnspacing=1.,handletextpad=.3,frameon=False)
for j,(key,title) in enumerate([("cos_old","A    Old loss descent cosine"),("delta_old","B    Old accuracy (pp)"),("delta_new","C    New accuracy (pp)")]):
    ax=axs[j]
    ax.axhspan(3.15,7.15,color="#f0f4f7")
    ax.set_title(title,loc="left",pad=11,fontsize=10.5)
    ax.axvline(0,color="#8394a5",lw=.9)
    ax.grid(axis="x",color="#d8e1e8",lw=.55)
    for offset,k,c in zip((-.19,0,.19),kinds,colors):
        ax.scatter([float(data[arm,k][key]) for arm in arms], y+offset, color=c,
                   edgecolor="white",s=30,lw=.45,zorder=3)
    ax.scatter([float(data[arm,"all"][key]) for arm in arms], y, marker="|",
               color="#15283b",s=126,lw=2,zorder=4)
    ax.set_yticks(y,names if j==0 else [""]*len(y))
    ax.set_ylim(7.16,-.55)
    ax.tick_params(length=0,pad=4)
    ax.margins(x=.12)
fig.text(.025,.052,"Cosines use development gradients after actions are fixed. Accuracy changes compare the positive rotation to ordinary training at the same point.",size=8.8,color="#495f75")
fig.savefig(out/"scale.png",dpi=160)
