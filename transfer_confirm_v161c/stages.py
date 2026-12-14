"""Display the stability/plasticity trade-off and a separately frozen replication."""
from pathlib import Path
import runpy
import csv
import json
import numpy as np

root=Path.cwd().parent
style=runpy.run_path(str(root/"transfer_competition_v160"/"plot.py"))
plt,green,blue,red,ink,muted,t=[style[n] for n in ("plt","green","blue","red","ink","muted","t")]
initial=root/"transfer_reserve_v161"
prior=root/"transfer_path_v161b"
current=Path.cwd()


def read(folder,name):
    with (folder/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def points(folder):
    return {r["arm"]:np.array([float(r[k]) for k in ("old","new")])
        for r in read(folder,"summary") if r["group"]=="vision"}


def run():
    discover=points(prior)
    stage=points(initial)
    results=points(current)
    gate=json.loads(Path("lock.json").read_text())["gate"]["primary"]
    assert gate=="relative"
    intervals={r["metric"]:[float(r[k]) for k in ("lo","delta","hi")] for r in read(current,"effects")
               if r["group"]=="vision" and r["arm"]==gate and r["reference"]=="plain"
               and r["metric"] in ("old","new")}
    fig=plt.figure(figsize=(12.5,6.55))
    style["heading"](fig,t("旧分和新分能否一起提高","Can both old and new accuracy improve?"),
        t("CIFAR-100  两任务开发集    /    ResNet-18 与 DeiT-Tiny 等权    /    探索和复核各 12 组，分开计算",
          "CIFAR-100   /   Two tasks   /   ResNet-18 and DeiT-Tiny   /   Two separate stages of 12 orders each"))
    ax=fig.add_axes([.088,.254,.388,.478])
    ax.set_title(t("探索阶段的旧分与新分","Discovery stage"),size=12,pad=17)
    ax.set_xlabel(t("旧任务准确率（%）","Old accuracy (%)"),labelpad=8)
    ax.set_ylabel(t("新任务准确率（%）","New accuracy (%)"),labelpad=6)
    ax.set(xlim=(51.05,69.4),ylim=(80.85,86.32))
    for a in [ax]:
        a.tick_params(length=0,pad=6)
        a.grid(color="#e7edf2",lw=.7,zorder=0)
    anchors=["base","integer_repair","joint_net","two","plain"]
    ax.plot(*np.array([stage[a] for a in anchors]).T,lw=1.6,ls="--",color="#7791a8",zorder=2)
    specs=[("base","Adam",(-8,10),"left",ink),("joint_net","v159d",(-11,11),"center",ink),
          ("two",t("两步","Two steps"),(-12,-5),"right",ink),("plain","v160e",(-12,-11),"right",ink),
          ("reserve","v161",(1,12),"left",red)]
    for key,name,offset,align,color in specs:
        pos=stage[key]
        ax.scatter(*pos,c=color,s=56,zorder=5,edgecolors="white")
        ax.annotate(name,pos,offset,textcoords="offset points",ha=align,fontsize=10,color=color)
    x,y=discover[gate]
    ax.scatter(x,y,s=79,marker="D",c=green,zorder=6,edgecolors="white")
    ax.annotate(t("相对分差","Relative"),(x,y),(0,14),textcoords="offset points",ha="center",fontsize=10,color=green)
    ax.text(.045,.087,t("虚线连接原有参照的开发均值","Dashed line links reference means"),
            transform=ax.transAxes,color=muted,size=9.2)
    bx=fig.add_axes([.594,.254,.357,.478])
    bx.set_title(t("相对分差方案与同流 v160e 的差值","Relative margins versus paired v160e"),size=12,pad=17)
    bx.set_xlabel(t("旧分变化（百分点）","Change on old (points)"),labelpad=8)
    bx.set_ylabel(t("新分变化（百分点）","Change on new (points)"),labelpad=6)
    from matplotlib.ticker import MaxNLocator
    bx.xaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True))
    bx.yaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True))
    first=discover[gate]-discover["plain"]
    second=results[gate]-results["plain"]
    assert np.allclose(second,[intervals[k][1] for k in ("old","new")])
    bound=max(.85,max(abs(first)),max(abs(v) for m in ("old","new") for v in intervals[m]))*1.2
    bx.set(xlim=(-bound,bound),ylim=(-bound,bound))
    bx.tick_params(length=0,pad=6)
    bx.fill_between([0,bound],0,bound,fc="#e7f5ef")
    bx.axhline(0,c="#92aab8",lw=.9)
    bx.axvline(0,c="#92aab8",lw=.9)
    bx.text(.97,.917,t("两项同升","Both improve"),transform=bx.transAxes,ha="right",color=green,fontsize=9.5)
    fmt=runpy.run_path(str(initial/"tables.py"))["fmt"]
    def label(name,x):
        return f"{name}   {fmt(x[0],True)}  /  {fmt(x[1],True)}"
    for j,k in enumerate(["old","new"]):
        lo,delta,hi=intervals[k]
        segment=np.array([[lo,hi],[second[1-j],second[1-j]]])
        bx.plot(*segment[::1-2*j],color=blue,lw=1.6)
    bx.scatter(*first,marker="D",s=78,color=green,ec="white",zorder=4,label=label(t("探索","Discovery"),first))
    bx.scatter(*second,s=98,color=blue,ec="white",zorder=5,label=label(t("复核","Confirmation"),second))
    bx.legend(loc="lower left",fontsize=9.5,frameon=False,handletextpad=.3,borderpad=.3)
    fig.text(.047,.053,t("右图交叉线为复核组两个差值各自的 95% 配对重抽区间。绿色象限表示旧分与新分的点估计同时提高。",
        "Whiskers are marginal paired 95% intervals on new orders. The green quadrant indicates two positive estimates."),size=10,color=muted)
    style["save"](fig,"tradeoff")


if __name__=="__main__":
    run()
