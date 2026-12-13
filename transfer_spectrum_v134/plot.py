"""Plot all unmodified trajectories. Every panel uses the same ten training fractions."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

out=Path("results")
with (out/"trajectories.csv").open() as stream:
    rows=list(csv.DictReader(stream))
colors={"adam":"#425C85","muon":"#CF6017","fogo":"#008373"}
models={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen2.5-1.5B LoRA"}
metrics=[("step_c","Single step","Top energy (%)"),
         ("concentration","Cumulative","Top energy (%)"),
         ("coherence","Step vs. drift","Cosine"),
         ("forget","Forgetting","Percentage pts"),
         ("new","New accuracy","Percent")]
fig,axs=plt.subplots(len(metrics),3,figsize=(12.3,11.6),sharex=True)
fig.subplots_adjust(left=.17,right=.98,bottom=.093,top=.873,hspace=.27,wspace=.22)
ink="#182D43"
fig.text(.04,.956,"Spectral concentration through task 2",fontsize=20,weight="bold",color=ink)
fig.text(.04,.922,"Two paired streams per model. Lines show means and faint bands span both observations.",
         fontsize=11,color="#506075")
for j,(model,title) in enumerate(models.items()):
    for i,(metric,label,unit) in enumerate(metrics):
        ax=axs[i,j]
        if i==0:
            ax.set_title(title,fontsize=13,loc="left",color=ink,weight="bold",pad=10)
        if j==0:
            x=.025
            y=(ax.get_position().y0+ax.get_position().y1)/2
            fig.text(x,y+.008,label,color=ink,fontsize=10.7,weight="bold",ha="left")
            fig.text(x,y-.01,unit,color="#596B7B",fontsize=9,ha="left")
        for arm,c in colors.items():
            r=[p for p in rows if p["setting"]==model and p["arm"]==arm]
            points=sorted(set(int(p["pct"]) for p in r))
            assert len(points)==10
            mult=100 if metric in ("step_c","concentration") else 1
            values=[[mult*float(p[metric]) for p in r if int(p["pct"])==t] for t in points]
            assert all(len(v)==2 for v in values)
            ax.fill_between(points,list(map(min,values)),list(map(max,values)),color=c,alpha=.095,lw=0)
            ax.plot(points,list(map(mean,values)),color=c,lw=1.9,marker="o",ms=3,
                    label={"adam":"Adam","muon":"Muon","fogo":"FOGO"}[arm])
        if metric in ("new","forget"):
            ax.set_ylim(min(ax.get_ylim()[0],0) if metric=="forget" else 0,102)
            ax.set_yticks([0,25,50,75,100])
        else:
            ax.set_ylim(bottom=min(ax.get_ylim()[0],0))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlim(-1,102)
        ax.grid(axis="y",color="#DAE3E9",linewidth=.7)
        ax.tick_params(axis="both",length=0,labelsize=8.5,colors="#476174",pad=4)
        ax.spines[:].set_visible(False)
        if i==len(metrics)-1:
            ax.set_xlabel("Task 2 progress (%)",fontsize=9,color=ink)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.986),
           frameon=False,ncol=3,columnspacing=1.2,fontsize=11)
fig.text(.04,.032,"Top energy = squared largest singular value / squared Frobenius norm. "
         "Matrix medians within runs. LoRA uses factor coordinates. Vertical scales vary.",
         fontsize=9,color="#506075")
fig.text(.04,.013,"Qwen with FOGO did not learn task 1 (0% full-vocabulary accuracy). Its zero accuracy drop does not indicate retention.",
         fontsize=9,color="#984714")
fig.savefig(out/"trajectories.png",dpi=160)
