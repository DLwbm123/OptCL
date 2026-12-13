from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent/"results"
with (out/"paired.csv").open() as f:
    raw=list(csv.DictReader(f))
arms=["raw","half","local","linear","reject","corrected"]
names=["Teacher","Half angle","Local bound","Global bound","Reject only","Corrected"]
colors={"cnn":"#216397","transformer":"#b55029","language":"#13806d"}
labels=["ResNet-18","DeiT-Tiny","Qwen LoRA"]
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "axes.labelcolor":"#293c4d","axes.titlecolor":"#152c40","text.color":"#142f42",
 "xtick.color":"#324c61","ytick.color":"#324c61"})
fig, ax = plt.subplots(1,3,figsize=(12,4.8))
fig.subplots_adjust(left=.115,right=.98,bottom=.18,top=.74,wspace=.24)
fig.text(.025,.913,"Limiting old-group pressure on new inputs",size=14,weight="bold")
fig.text(.025,.835,"One endpoint intervention  /  Nine new streams  /  Each point compares with the unmodified endpoint",color="#495f75")
handles=[Line2D([0],[0],marker="o",color=c,lw=0,label=n) for n,c in zip(labels,colors.values())]
fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.99,.979),ncol=3,frameon=False,columnspacing=.9,handletextpad=.25)
for j,(key,title) in enumerate([("delta_check","A    Held-out pressure"),("delta_old","B    Old accuracy (pp)"),("delta_new","C    New accuracy (pp)")]):
    a=ax[j]
    a.set_title(title,loc="left",pad=10)
    a.axhspan(4.55,5.45,color="#eaf3f0")
    a.axvline(0,color="#91a3b0",lw=1)
    if j==2:
        a.axvline(-1,color="#c15a3d",ls="--",lw=1)
    for idx,name in enumerate(arms):
        rows=[r for r in raw if r["arm"]==name]
        vals=[float(r[key]) for r in rows]
        a.plot([min(vals),max(vals)],[idx,idx],color="#c5ced7",lw=1.4)
        for row,v in zip(rows,vals):
            shift=((int(row["i"])-1)%3-1)*.2+((int(row["i"])-1)//3-1)*.048
            a.scatter(v,idx+shift, color=colors[row["kind"]],edgecolor="white",s=25,lw=.45,zorder=3)
        a.scatter(sum(vals)/len(vals),idx,marker="|",s=150,lw=2,color="#192e3f",zorder=4)
    a.set_yticks(range(6),names if j==0 else [""]*6)
    a.set_ylim(5.55,-.55)
    a.tick_params(length=0,pad=4)
    a.margins(x=.12)
fig.text(.025,.049,"Pressure uses the negative log probability outside the old group. Black ticks mark means. The dashed line marks a one-point drop.",size=8.85,color="#40566d")
fig.savefig(out/"tradeoff.png",dpi=160)
