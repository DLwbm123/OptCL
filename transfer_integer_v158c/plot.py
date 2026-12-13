from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.ticker import LogLocator,FuncFormatter

out=Path(__file__).resolve().parent/"results"


def table(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def render():
    families={f.name for f in fonts.fontManager.ttflist}
    font=next((s for s in ["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC"]
               if s in families),None)
    if font:
        plt.rcParams["font.family"]=[font,"DejaVu Sans"]
    def t(zh,en):
        return zh if font else en
    fig=plt.figure(figsize=(13,9.0),facecolor="white")
    gs=fig.add_gridspec(2,1,left=.1,right=.965,top=.833,bottom=.115,hspace=.72)
    top,bottom=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
    ink="#153553"
    accent="#087f78"
    warn="#ae5021"
    pale="#d1dfe7"
    fig.text(.05,.943,t("整数求解精度和跨类序的实际表现","Integer solution quality and accuracy across task orders"),size=19,color=ink,weight="bold")
    for ax in (top,bottom):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(axis="y",color=pale,alpha=.63)
        ax.tick_params(length=0,pad=8,colors=ink,labelsize=9)
        ax.set_axisbelow(True)
    top.set_title(t("a    双约束方案的目标上界与实际值之差，越小越好","a    Dual-floor objective gap, smaller is better"),
                  loc="left",color=ink,fontsize=13,pad=17)
    rows=[r for r in table("rounding") if r["arm"]=="integer_repair"]
    rows.sort(key=lambda r:(["cnn","transformer","language"].index(r["kind"]),r["order"]))
    loc=np.arange(len(rows))
    original=np.maximum([float(r["previous_gap"]) for r in rows],1.e-8)
    revised=np.maximum([float(r["gap"]) for r in rows],1.e-8)
    top.scatter(loc,original,color=warn,s=48,label=t("原取整","Original rounding"),zorder=3)
    top.scatter(loc,revised,color=accent,s=24,label=t("扩大取整范围","Expanded set"),zorder=4)
    top.vlines(loc,revised,original,lw=2,color="#a6bfcd")
    top.set_yscale("log")
    top.set_xticks(loc,[r["order"] for r in rows])
    top.yaxis.set_major_locator(LogLocator(numticks=6))
    top.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:.8f}".rstrip("0").rstrip(".")))
    top.tick_params(which="minor",length=0)
    top.set_xlim(-.6,17.6)
    for x in (5.5,11.5):
        top.axvline(x,color=pale,ls="--")
    for x,label in ((2.5,"ResNet-18"),(8.5,"DeiT-Tiny"),(14.5,"Qwen LoRA")):
        top.text(x,-.22,label,transform=top.get_xaxis_transform(),ha="center",fontsize=10,color=ink)
    top.legend(loc="lower right",bbox_to_anchor=(1.,1.046),ncol=2,fontsize=10,frameon=False)
    bottom.set_title(t("b    原 v158 均分相对三个对照的变化（百分点）","b    Original exchange vs. three controls (points)"),
                     loc="left",color=ink,fontsize=13,pad=17)
    colors=["#859eb5",accent,warn]
    names=[t("普通训练","Base"),t("直接平均 P","Pooled P"),t("逐平面保护","Local")]
    orders=table("by_order")
    bottom.axhline(0,color="#7d95a9",lw=1.)
    for j,ref in enumerate(("base","pool","local")):
        seq=sorted((r for r in orders if r["reference"]==ref),key=lambda r:r["order"])
        x=np.arange(len(seq))
        bottom.bar(x+(j-1)*.245,[float(r["avg"]) for r in seq],width=.235,label=names[j],color=colors[j])
    bottom.set_xlim(-.6,17.6)
    bottom.set_xticks(x,[r["order"] for r in seq])
    for i in (5.5,11.5):
        bottom.axvline(i,color=pale,ls="--")
    bottom.legend(loc="lower right",bbox_to_anchor=(1.,1.046),fontsize=10,frameon=False,ncol=3)
    fig.text(.05,.028,t("上图为本次 18 条配对流，对数纵轴。下图为三轮 18 个类序、54 条流，每个类序内三个模型等权。两图横轴含义不同。",
        "Top panel uses a log scale over the 18 new streams. Bottom shows 18 orders from 54 streams, weighting the three models equally within each order."),
        size=10,color="#4c6878")
    fig.savefig(out/"precision.png",dpi=132)
    plt.close(fig)


if __name__=="__main__":
    render()
