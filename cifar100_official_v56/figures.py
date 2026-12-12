"""Rebuild two vector figures from the aggregate official metrics."""
import csv
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
COLORS = {"block":"#0063B2","fogo":"#BD5018","adam":"#5B6371","frozen":"#247764",
          "profile":"#9B4EAD","vector":"#786452","muon":"#9A7513","scalar":"#BE6864",
          "lifted":"#227D90","noold":"#6F7559"}
NAMES = {"block":"Response allocation","vector":"Fixed by block","profile":"Fixed schedule",
         "adam":"Adam","fogo":"FOGO","frozen":"Frozen features","muon":"Muon",
         "scalar":"Adaptive scalar","lifted":"FOGO + allocation","noold":"Without old responses"}
NAMES.update(dual="OptCL",frame="Rotation-adjusted",total="Full rotation",
             still="Rotation, long-term",label="Label transfer",retract="Retraction only",
             coherent="View-consistent",paired="Paired views",offline="Both fixed",
             hybrid="Fixed long-term",static="Fixed residual",history="Separated history",
             frontier="Blockwise deployment",prior="Incremental transfer")
plt.rcParams.update({"font.size":9.5,"axes.titleweight":"bold","font.family":"DejaVu Sans",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#BDC6D3",
                     "axes.labelcolor":"#293748","text.color":"#182638","axes.titlecolor":"#182638",
                     "xtick.color":"#46576A","ytick.color":"#46576A","axes.axisbelow":True,
                     "svg.fonttype":"none","pdf.fonttype":42})


def values(folder):
    with (folder/"individual.csv").open() as f:
        records = list(csv.DictReader(f))
    def get(arm, head, metric):
        return np.array([float(r[metric]) for r in records if r["arm"]==arm and r["head"]==head])
    return get


def ci(x):
    return t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))


def figure(folder,spec):
    p = spec["primary"]
    shared = spec["head"]
    samples = len(spec["pairs"])
    stats = values(folder)
    arms = [p,"fogo","muon","adam","frozen","profile"]
    arms = [arm for arm in arms if arm in spec["arms"]]
    colors = {arm:COLORS.get(arm,"#0063B2") for arm in arms}
    fig, ax = plt.subplots(2,2,figsize=(13.7,8.8))
    fig.subplots_adjust(left=.131,right=.976,top=.835,bottom=.128,wspace=.29,hspace=.44)
    handles = [Line2D([0],[0],color=colors[a],lw=2.4,ls="--" if a in ("profile","frozen") else "-",
                      label=NAMES.get(a,a)) for a in arms]
    fig.legend(handles=handles,frameon=False,ncol=len(arms),loc="upper left",bbox_to_anchor=(.067,.934))
    fig.text(.07,.95,"What changes when every method uses the same classifier?",
             weight="bold",fontsize=17)
    steps = np.arange(1,11)*10
    for i,(head,title) in enumerate([("raw","A    Original classifier"),(shared,"B    Shared ridge readout")]):
        a = ax[0,i]
        for arm in reversed(arms):
            if arm=="frozen" and head=="raw":
                continue
            curves = []
            for _,seed in spec["pairs"]:
                trace = json.loads((folder.parent/f"{seed}-{arm}.json").read_text())["matrices"][head]
                curves.append([np.mean([s["seen"] for s in row]) for row in trace])
            array = np.asarray(curves)
            m = array.mean(0)
            if arm in (p,"fogo"):
                err = ci(array)
                a.fill_between(steps,m-err,m+err,color=colors[arm],alpha=.11,lw=0)
            a.plot(steps,m,"--" if arm in ("frozen","profile") else "-",color=colors[arm],
                   lw=2.6 if arm==p else 1.6,marker="o" if arm==p else None,ms=3.4,
                   zorder=3 if arm=="profile" else 2)
        a.set(title=title,xlabel="Classes seen",ylabel="Accuracy on all seen classes",
              ylim=(0,100),xlim=(8,102),xticks=steps)
        a.yaxis.set_major_formatter(PercentFormatter(100))
        a.grid(axis="y",color="#E4E9EF")
    a = ax[1,0]
    a.axvline(0,color="#95A3B2",ls="--",lw=1)
    comparison = [arm for arm in ("adam","muon","fogo","frozen","vector","profile","offline","block")
                  if arm in spec["arms"] and arm!=p]
    for j,name in enumerate(comparison):
        diff = stats(p,shared,"acc")-stats(name,shared,"acc")
        a.scatter(diff,j+np.linspace(-.15,.15,samples),s=13,color="#5597CF",alpha=.62,edgecolor="none")
        a.errorbar(diff.mean(),j,xerr=ci(diff),marker="D",ms=5,capsize=3,lw=1.6,color="#003F78")
        a.text(.992,j,f"{diff.mean():+.2f}",ha="right",va="center",color="#123254",
               transform=a.get_yaxis_transform(),fontsize=9)
    lo,hi=a.get_xlim()
    a.set_xlim(lo,hi+.12*(hi-lo))
    a.set(yticks=range(len(comparison)),yticklabels=[NAMES.get(a,a) for a in comparison],
          title="C    Paired final accuracy gain",xlabel="OptCL minus reference with shared readout (pp)")
    a.invert_yaxis()
    a.grid(axis="x",color="#E4E9EF")
    a = ax[1,1]
    for arm in arms:
        old,new = stats(arm,shared,"old"),stats(arm,shared,"last")
        a.errorbar(old.mean(),new.mean(),xerr=ci(old),yerr=ci(new),color=colors[arm],lw=1.75,
                   fmt="o" if arm!=p else "D",ms=6,capsize=3)
    a.set(title="D    Retention and adaptation at task 10",xlabel="Previous 90 classes",ylabel="Newest 10 classes")
    a.grid(color="#E4E9EF")
    for axis in (a.xaxis,a.yaxis):
        axis.set_major_formatter(PercentFormatter(100))
    for a in ax.flat:
        a.title.set_fontsize(11)
    fig.text(.07,.043,f"CIFAR-100 official test  /  {samples} paired runs  /  no replay  /  no task ID at inference",
             fontsize=9.5,weight="bold")
    fig.text(.07,.019,"Shaded bands for OptCL and FOGO, and error bars, show pointwise 95% t intervals. "
             "Points in C mark individual pair differences. Panels C and D use the shared readout.",fontsize=8.5)
    fig.savefig(folder/"outcomes.png",dpi=160)
    fig.savefig(folder/"outcomes.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def confusions(folder,spec):
    with (folder/"competition.csv").open() as f:
        lines = list(csv.DictReader(f))
    fig,axs = plt.subplots(2,4,figsize=(16.8,8.7))
    fig.subplots_adjust(left=.057,right=.925,bottom=.086,top=.858,wspace=.14,hspace=.27)
    cols = ("adam","muon","fogo",spec["primary"])
    for a,(arm,h) in zip(axs.flat,[(name,kind) for kind in ("raw",spec["head"]) for name in cols]):
        rows = [r for r in lines if r["arm"]==arm and r["head"]==h]
        assert len(rows)==100
        matrix = np.zeros((10,10))
        for row in rows:
            matrix[int(row["true_task"])-1,int(row["predicted_task"])-1]=float(row["pct"])
        im = a.imshow(matrix,cmap="Blues",vmin=0,vmax=100,interpolation="none")
        a.set(xticks=range(10),xticklabels=range(1,11),yticks=range(10),yticklabels=range(1,11),
              title=NAMES.get(arm,arm)+("  /  original" if h=="raw" else "  /  shared ridge"))
        for i in range(10):
            for j in range(10):
                if i==j or matrix[i,j]>=9.5:
                    a.text(j,i,f"{matrix[i,j]:.0f}",ha="center",va="center",fontsize=8.2,
                           color="white" if matrix[i,j]>=57 else "#123254")
    fig.colorbar(im,cax=fig.add_axes([.94,.18,.009,.58]),label="Predicted group frequency (%)")
    fig.text(.057,.945,"Which class groups take the predictions?",fontsize=16,weight="bold")
    fig.text(.057,.905,"Rows show the true group. Columns show the predicted group after all ten tasks. "
             "Diagonal entries include within-group errors. Labels show the diagonal and entries rounding to at least 10%.",fontsize=9.5)
    fig.supxlabel("Predicted group",y=.03,fontsize=10)
    fig.supylabel("True group",x=.018,fontsize=10)
    fig.savefig(folder/"competition.png",dpi=160)
    fig.savefig(folder/"competition.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    spec = json.loads((ROOT/"lock.json").read_text())
    for name,cohort in spec["cohorts"].items():
        out = ROOT/"results"/name
        figure(out,cohort)
        confusions(out,cohort)
