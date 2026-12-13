"""Rebuild the two reading guides from aggregate output only."""
from pathlib import Path
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parent/"results"
with (out/"paired.csv").open() as f:
    data = list(csv.DictReader(f))
arms = ["raw","mean","joint","teacher","current","fixed","inside","profile"]
names = ["Original","Mean CE","Joint","Teacher","Current","Fixed","Within","Profile"]
colors={"cnn":"#2667A1","transformer":"#B74721","language":"#098273"}
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})


def panel(path,title,desc,metrics,foot):
    fig,ax = plt.subplots(1,3,figsize=(12.5,5.9))
    fig.subplots_adjust(left=.126, right=.979, top=.75, bottom=.173,wspace=.18)
    fig.text(.023,.912,title,size=14,weight="bold")
    fig.text(.023,.837,desc,size=10,color="#405567")
    handles=[Line2D([0],[0],marker="o",color=c,lw=0,label=n) for n,c in zip(labels,colors.values())]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.989,.969),ncol=3,
               frameon=False,columnspacing=.9,handletextpad=.25)
    for j,(key,subtitle) in enumerate(metrics):
        a=ax[j]
        a.set_title(subtitle,loc="left",pad=10)
        a.axhspan(len(arms)-1.44,len(arms)-.56,color="#e8f5f0")
        a.axvline(0,color="#9aa8b2",lw=1)
        if key=="delta_new":
            a.axvline(-1,color="#ae492d",ls="--",lw=1)
        for idx,name in enumerate(arms):
            rows=[r for r in data if r["arm"]==name]
            values=[float(r[key]) for r in rows]
            assert len(values)==9
            a.plot([min(values),max(values)],[idx,idx],color="#bcc8d4",lw=1.4,zorder=1)
            for row,v in zip(rows,values):
                shift=((int(row["i"])-1)%3-1)*.224+((int(row["i"])-1)//3-1)*.052
                a.scatter(v,idx+shift,c=colors[row["kind"]],edgecolors="white",s=25,lw=.4,zorder=3)
            a.scatter(sum(values)/len(values),idx,marker="|",s=155,lw=2.4,color="#152C40",zorder=4)
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
        a.set_yticks(range(len(arms)),names if j==0 else [""]*len(arms))
        a.tick_params(axis="both",length=0,pad=6)
        a.set_ylim(len(arms)-.48,-.55)
        a.grid(axis="y",color="#eaeef0",lw=.7)
        a.margins(x=.07)
    fig.text(.023,.055,foot,color="#425669",size=9)
    fig.savefig(out/(path+".png"),dpi=170,facecolor="white")
    plt.close(fig)


panel("accuracy","Removing a shared shift from the objective",
      "One endpoint rotation. All changes are measured in percentage points with the unmodified readout.",
      [("delta_old","A    Old accuracy"),("delta_new","B    New accuracy"),("delta_old_within","C    Old, within task")],
      "Each point is a paired stream. Black bars mark means. The dashed line marks the single-stream floor of −1 pp for new accuracy.")
arms = ["fixed","inside","profile","eq_fixed","eq_inside","eq_profile"]
names = ["Fixed","Within","Profile","Fixed · equal","Within · equal","Profile · equal"]
panel("distance","Does the direction matter at equal distance?",
      "Natural rotation lengths in the first three rows. Common rotation length within each stream in the final three rows.",
      [("delta_avg","A    Mean accuracy"),("delta_auc","B    Group AUC"),("delta_common","C    Common-set AUC")],
      "All values are paired percentage-point differences from the unmodified endpoint. AUC ignores shifts shared across inputs.")
