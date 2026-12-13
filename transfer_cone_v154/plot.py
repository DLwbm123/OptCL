"""Display deployable branches and information diagnostics as two disjoint groups."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parent/"results"
with (out/"paired.csv").open() as handle:
    rows = list(csv.DictReader(handle))
labels = ["Original", "New only", "Equal", "Normalized", "Maximin",
          "Old inputs · equal","Old inputs · maximin", "Old labels · equal","Old labels · maximin"]
arms = ["raw","current","fixed","normalized","maximin","soft_fixed","soft_maximin",
        "label_fixed","label_maximin"]
c = {"cnn":"#226ca3","transformer":"#bc5226","language":"#147955"}
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
    "text.color":"#142f42","axes.titlecolor":"#152c40","xtick.color":"#324c61","ytick.color":"#324c61"})
fig,axs=plt.subplots(1,3,figsize=(13,6.5))
fig.subplots_adjust(left=.184,right=.973,top=.785,bottom=.147,wspace=.18)
fig.text(.025,.923,"Can the same rotations serve both tasks?",weight="bold",size=14)
fig.text(.025,.855,"Changes from ordinary training in percentage points. Every dot averages two disjoint old-task evaluation folds.",size=10,color="#405567")
handles=[Line2D([0],[0],marker="o",color=color,ls="none",label=name)
         for name,color in zip(["ResNet-18","DeiT-Tiny","Qwen LoRA"],c.values())]
fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.982,.969),ncol=3,frameon=False,
           columnspacing=1.,handletextpad=.2)
positions=[0,1,2,3,4,5.55,6.55,7.55,8.55]
for j,(key,title) in enumerate([("delta_old","A    Old accuracy"),("delta_new","B    New accuracy"),
                               ("delta_old_within","C    Old, within task")]):
    a=axs[j]
    a.set_title(title,loc="left",pad=10)
    a.axhspan(5.05,9.04,color="#fff5e9")
    a.axhspan(3.53,4.47,color="#e6f3f1")
    a.axvline(0,lw=.9,c="#8193a4")
    if j==1:
        a.axvline(-1,lw=.9,c="#ba4224",ls="--")
    for arm,pos in zip(arms,positions):
        selected = [r for r in rows if r["arm"]==arm]
        x = [float(r[key]) for r in selected]
        assert len(x)==9
        a.hlines(pos,min(x),max(x),colors="#bec9d3",lw=1.4)
        for row,value in zip(selected,x):
            g,h = divmod(int(row["i"])-1,3)
            shift=(h-1)*.225+(g-1)*.062
            a.scatter(value,pos+shift,c=c[row["kind"]],s=26,edgecolors="white",lw=.4,zorder=3)
        a.scatter(sum(x)/9,pos,marker="|",s=165,lw=2.4,color="#182c3c",zorder=4)
    a.set_yticks(positions,labels if j==0 else [""]*9)
    a.set_ylim(9.04,-.5)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    a.tick_params(length=0,pad=6)
    a.margins(x=.07)
fig.text(.021,.626,"New inputs\nonly",rotation=90,ha="center",va="center",color="#147461",weight="bold")
fig.text(.021,.278,"Offline\ndiagnostic",rotation=90,ha="center",va="center",color="#9A4813",weight="bold")
fig.text(.025,.048,"Black bars are means. Orange shading requires separate old development inputs. The dashed line is the new-task floor of −1 pp.",color="#455969")
fig.savefig(out/"information.png",dpi=160,facecolor="white")
