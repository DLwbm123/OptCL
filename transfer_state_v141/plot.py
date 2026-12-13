"""Plot state transplants, direction persistence and out-of-seed prediction."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

out=Path("results")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))
def get(rows,col,**query):
    return np.array([float(r[col]) for r in rows if all(r[k]==v for k,v in query.items())])

steps=read("trajectory")
states=read("states")
pred=read("forecasts")
bound=read("bounds")
x=np.arange(6)
ticks=["0","1","5","15","30","End"]
fig,axes=plt.subplots(2,2,figsize=(12,8))
a,b,c,d=axes.ravel()
colors=["#008174","#7d589e","#d07328"]
for j,(key,label) in enumerate([("impulse","One rotation"),("111","Prefix, then off"),("continue","Always on")]):
    for ax,col in [(a,"ratio"),(b,"cosine")]:
        data=np.stack([get(steps,col,arm=key,lag=t.lower()) for t in ticks])
        y=np.median(data,1)
        ax.plot(x,y,marker="o",lw=2,label=label,color=colors[j],ms=5)
        low,high=np.percentile(data,[25,75],axis=1)
        ax.fill_between(x,low,high,color=colors[j],alpha=.085)
a.set_yscale("log")
a.axhline(1,color="#87929e",ls="--",lw=1)
a.set_title("A   Distance / initial perturbation",loc="left")
a.legend(frameon=False,fontsize=9)
b.set_title("B   Alignment with the initial perturbation",loc="left")
b.axhline(0,color="#87929e",ls="--",lw=1)
b.set_ylim(min(-.09,b.get_ylim()[0]),1.07)
for j,(kind,label) in enumerate([("cnn","ResNet-18"),("transformer","DeiT-Tiny"),("language","Qwen LoRA")]):
    for k,field in enumerate(["retain_moments","remove_first","remove_second","nonlinear"]):
        yy=get(states,field,kind=kind)
        c.scatter(k+j*.23-.23+np.linspace(-.043,.043,len(yy)),yy,s=24,color=colors[j],alpha=.85,
                  label=label if k==0 else None)
c.set_xticks(range(4),["Swap both","First only","Second only","Interaction"])
c.set_title("C   Endpoint difference / released drift",loc="left")
c.axhline(.1,ls="--",lw=1,color="#87929e")
c.set_ylim(0,c.get_ylim()[1]*1.22)
c.legend(frameon=False,fontsize=8,ncol=3,loc="upper left")
for label,model,color in [("Drift only","D",colors[1]),("Four directions","DCMV",colors[0]),("Post-hoc lower bound","oracle","#565e64")]:
    y=[np.mean(get(bound,"best_error",lag=t.lower(),model="DCMV") if model=="oracle" else
               get(pred,"error",lag=t.lower(),model=model)) for t in ticks[1:]]
    d.plot(x[1:],y,color=color,marker="o",ms=5,lw=2,ls="--" if model=="oracle" else "-",label=label)
d.set_title("D   Relative error of predicted drift",loc="left")
d.legend(frameon=False,fontsize=9)
for ax in [a,b,d]:
    lo=int(ax is d)
    ax.set_xticks(x[lo:],ticks[lo:])
    ax.set_xlabel("Steps after the fork",size=9,color="#59636c")
for ax in (a,b,c,d):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce4e8",lw=.7)
    ax.tick_params(length=0,labelsize=9,pad=5)
    ax.title.set_size(11)
fig.subplots_adjust(left=.075,right=.98,bottom=.125,top=.885,hspace=.42,wspace=.19)
fig.text(.05,.952,"What remains after the rotations stop?",weight="bold",size=17)
fig.text(.05,.035,"A–B show the median and middle 50% of nine streams. C shows individual streams. D compares forecasts with a retrospective bound.\nEnd is 330 steps after the fork for images and 60 for language. Each trajectory is compared with its own unrotated run.",size=9)
fig.savefig(out/"state.png",dpi=150)
