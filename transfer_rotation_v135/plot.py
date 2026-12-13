"""Small multiples of paired accuracy differences in percentage points."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from tables import load, kinds, sides, signals

data=load("summary")
by={(r["kind"],r["signal"],r["side"]):r for r in data}
coords=[(k,s) for k in kinds for s in signals]
keys=["contrast_old","base_delta_old","base_delta_new"]
titles=["Old: forward − reverse","Old: forward − original","New: forward − original"]
cells=np.array([[[float(by[k,s,a][key]) for a in sides] for k,s in coords] for key in keys])
fig,axes=plt.subplots(1,3,figsize=(12.4,6.35))
fig.subplots_adjust(left=.237,right=.975,top=.762,bottom=.164,wspace=.14)
ink="#172E44"
fig.text(.032,.923,"What changes when the singular values stay fixed?",fontsize=19,weight="bold",color=ink)
fig.text(.032,.861,"Accuracy differences in percentage points. Positive values favour the forward rotation. Each cell averages paired training streams.",fontsize=10.1,color="#425C70")
vmax=max(abs(cells).max(),.01)
norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
for j,(ax,m,t) in enumerate(zip(axes,cells,titles)):
    ax.set_title(t,size=11.5,weight="bold",color=ink,pad=11)
    ax.imshow(m,aspect="auto",norm=norm,cmap="BrBG",interpolation="none")
    ax.set_xticks(range(3),["Left","Right","Both"])
    ax.set_yticks(range(9),["Boundary","Current","Random"]*3 if j==0 else [])
    ax.tick_params(length=0,labelsize=10,pad=7,colors=ink)
    ax.spines[:].set_visible(False)
    for i in range(9):
        for l in range(3):
            v=m[i,l]
            label=f"{v:+.2f}" if abs(v)>=.005 else "0.00"
            ax.text(l,i,label,ha="center",va="center",fontsize=10.5,
                    color="white" if abs(v)>vmax*.59 else ink)
    for gap in [2.5,5.5]:
        ax.axhline(gap,color="white",lw=4)
    if j==0:
        for i,name in enumerate(["ResNet-18\n6 streams","DeiT-Tiny\n6 streams","Qwen LoRA\n4 streams"]):
            fig.text(.031,.762-(i+.5)*(.762-.164)/3,name,ha="left",va="center",color=ink,size=11,weight="bold")
fig.text(.032,.064,"Boundary uses gradients stored after task 1. Current recomputes them on old training examples after task 2 and is diagnostic only.",color="#425C70",size=9.5)
fig.text(.032,.03,"Random is an equal-angle control. The two Qwen + FOGO runs with zero task-1 accuracy are reported separately.",color="#425C70",size=9.5)
fig.savefig("results/paired.png",dpi=155)
