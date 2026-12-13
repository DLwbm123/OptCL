from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

out=Path(__file__).resolve().parent/"results"
with (out/"paired.csv").open() as fp:
    rows = [r for r in csv.DictReader(fp) if r["arm"]=="joint"]
assert len(rows)==9
mpl.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
 "text.color":"#142f42","axes.titlecolor":"#152c40","xtick.color":"#324c61","ytick.color":"#324c61"})
labels=[dict(cnn="ResNet", transformer="DeiT",language="Qwen")[r["kind"]]+"  "+r["order"] for r in rows]
fig,axes=plt.subplots(1,3,figsize=(12,5.8))
fig.subplots_adjust(left=.127,right=.978,top=.756,bottom=.15,wspace=.185)
fig.text(.025,.91,"Does a common shift explain retention?",weight="bold",size=14)
fig.text(.025,.837,"Changes from the ordinary endpoint in percentage points. Each row reuses one frozen pair.",size=10,color="#405567")
marks=[("delta","Rotation","#176496","o"),("placebo","Shift alone","#b04a22","^"),("centered","Shift removed","#167860","s")]
fig.legend(handles=[Line2D([0],[0],marker=m,color=c,ls="none",label=label)
           for _,label,c,m in marks],loc="upper right",bbox_to_anchor=(.99,.972),ncol=3,frameon=False,columnspacing=.8,handletextpad=.25)
for j,(name,subtitle) in enumerate([("old","A    Old accuracy"),("new","B    New accuracy"),("delta_common","C    Common-set AUC")]):
    ax=axes[j]
    ax.set_title(subtitle,loc="left",pad=10)
    ax.axvline(0,lw=1,c="#8193a4")
    ax.axhspan(2.52,5.48,color="#eff4f8")
    for i,r in enumerate(rows):
        if j==2:
            val=float(r[name])
            ax.hlines(i,0,val,color="#849db3",zorder=2)
            ax.scatter(val,i,c="#176496",s=27,zorder=3)
        else:
            v=[float(r[name+"_"+k]) for k,_,_,_ in marks]
            ax.hlines(i,min(v),max(v),colors="#bcc8d4",lw=1.5)
            for idx,(_,label,c,m) in enumerate(marks):
                ax.scatter(v[idx],i+(idx-1)*.15,c=c,s=28,marker=m,edgecolors="white",linewidth=.4,zorder=3)
    ax.set_yticks(range(9),labels if j==0 else [""]*9)
    ax.set_ylim(8.5,-.5)
    ax.tick_params(length=0,pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=.1)
fig.text(.024,.042,"Panel C compares group ranking on the same eligible inputs. A constant offset cancels in every old–new score difference.",color="#425669",size=9)
fig.savefig(out/"ranking.png",dpi=165,facecolor="white")
