"""Matched screening and joint solutions. The lower panel uses H as the event reference."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fonts
import numpy as np

root=Path(__file__).resolve().parent/"results"


def render():
    with (root/"outcomes.csv").open() as f:
        data={r["arm"]:r for r in csv.DictReader(f) if r["group"]=="all"}
    installed={f.name for f in fonts.fontManager.ttflist}
    zh=next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC")
             if s in installed),None)
    if zh:
        plt.rcParams["font.family"]=[zh,"DejaVu Sans"]
    def t(a,b):
        return a if zh else b
    ink="#173850"
    hint="#526f80"
    pale="#e5edf1"
    amber="#af522b"
    teal="#047c70"
    fig=plt.figure(figsize=(12,8.6),facecolor="white")
    def label(x,y,a,b,size=11,c=ink,w="normal"):
        fig.text(x,y,t(a,b),color=c,fontsize=size,weight=w)
    def fmt(v):
        return f"{v:+.3f}" if abs(v)>=.0005 else "0.000"
    label(.048,.927,"在求解时加入教师保护，能否改善真实分数？",
          "Does including teacher protection in the solver improve accuracy?",19,w="bold")
    label(.048,.881,"18 条配对开发流     /     相对同流 v158c 方案 H     /     旧、新、均分的单位为百分点，越高越好",
          "18 development streams     /     Matched changes from v158c (H)     /     Accuracy in points, higher is better",11,hint)
    left=["guard_coupled","protected","guard_ce"]
    right=["joint","joint_net","joint_ce"]
    labels=t(["联合边界扰动","净错误上界","完整交叉熵"],["Paired perturbation","Net bound","Cross-entropy"])
    label(.048,.816,"事后检查教师","Screen after solving",11,amber,"bold")
    label(.273,.816,"联合求解和检查教师","Joint solve and screen",11,teal,"bold")
    label(.557,.816,"两种方案使用相同半径、相同验收要求","Same radii and acceptance criteria",10.5,hint)
    for i,(k,title) in enumerate(zip(["old","new","avg","moved"],
             t(["旧任务","新任务","两任务均分","改动流数"],["Old","New","Average","Streams changed"]))):
        ax=fig.add_axes([.21+.195*i,.519,.175,.231])
        ax.set_ylim(-.5,2.5)
        ax.set_title(title,color=ink,fontsize=12,pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        u,v=[[float(data[x][k]) for x in seq] for seq in (left,right)]
        size=max(.05,np.max(np.abs([u,v])))
        ax.set_xlim((-1.,24.) if i==3 else (-1.82*size,1.82*size))
        for y in (0,.5,1.5,2.5):
            if y:
                ax.axhline(y,color=pale,lw=1.)
        ax.axvline(0.,color="#94adbb",lw=.9)
        for j,(a,b) in enumerate(zip(u,v)):
            if i==0:
                ax.text(-.04,2-j,labels[j],ha="right",va="center",color=ink,fontsize=11,
                        transform=ax.get_yaxis_transform(),weight="bold" if not j else "normal")
            for dy,val,c in ((.175,a,amber),(-.175,b,teal)):
                q=round(val*18) if i==3 else val
                text=str(q) if i==3 else fmt(q)
                ax.barh(2-j+dy,q,height=.18,color=c)
                side=1. if q>=-.0005 else -1.
                ax.text(q+side*(.7 if i==3 else size*.06),2-j+dy,text,
                        va="center",ha="left" if side==1. else "right",color=c,fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    label(.048,.445,"主方案中，新样本从 H 到联合解的直接变化",
          "Direct changes on new examples from H to the paired joint solution",13,w="bold")
    label(.048,.398,"由对变错","Correct to wrong",11,amber,"bold")
    label(.273,.398,"由错变对","Wrong to correct",11,teal,"bold")
    label(.557,.398,"比例以各面板全部样本为分母","Events as a share of all panel inputs",10.5,hint)
    panels=["risk","check","new"]
    panel_names=t(["选向 A","独立 B","开发 D"],["Selection A","Held out B","Development D"])
    v=data["joint"]
    maxval=max(.1,max(float(v[p+"_h_"+k]) for p in panels for k in ("lost","won")))
    for j,p in enumerate(panels):
        ax=fig.add_axes([.05+.31*j,.18,.285,.159])
        ax.set(xlim=(0,1.42*maxval),ylim=(-.45,1.5),xticks=[],yticks=[])
        ax.set_title(panel_names[j],color=ink,fontsize=11,pad=6,loc="left")
        lost,won=[float(v[p+"_h_"+k]) for k in ("lost","won")]
        for y,q,c in [(1,lost,amber),(0,won,teal)]:
            ax.barh(y,q,height=.45,color=c)
            ax.text(q+.03*maxval,y,f"{q:.3f}%",color=c,va="center",fontsize=10.3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        val=fmt(won-lost)
        label(.05+.31*j,.136,"新任务净变化  "+val+" 点","New accuracy  "+val+" points",11,ink,"bold")
    label(.048,.059,"每个方案都保留未调整的流。各列独立刻度。下图纠正率减去翻错率即为新任务准确率的改变量。",
         "Unchanged streams are included. Column scales differ. New accuracy change equals recoveries minus reversals.",10,hint)
    fig.savefig(root/"joint.png",dpi=140)
    plt.close(fig)
    # Original objective only. All three studies used the same training and decision rules.
    studies=[root.parent.parent/k/"results" for k in ("transfer_boundary_v159","transfer_signed_v159b")]
    points=[]
    for folder in [*studies,root]:
        with (folder/"finite.csv").open() as f:
            paired={(r["i"],r["arm"]):r for r in csv.DictReader(f)}
        for j in range(1,19):
            a,b=[paired[str(j),arm] for arm in ("boundary","integer_repair")]
            assert (a["kind"],a["order"],a["seed"])==(b["kind"],b["order"],b["seed"])
            def diff(k):
                return float(a[k])-float(b[k])
            points.append((a["kind"],-diff("new_boundary"),diff("new"),diff("old")))
    assert len(points)==54
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.8),sharey=True,facecolor="white")
    fig.subplots_adjust(left=.09,right=.97,bottom=.238,top=.731,wspace=.126)
    label(.045,.903,"原始边界方案的 54 条配对结果",
          "Original boundary objective across 54 paired development streams",18.5,w="bold")
    label(.045,.834,"每个点都与同一条流的 v158c 对照 H 比较，纵轴为新任务准确率变化。",
          "Each point compares the original v159 solution with its own v158c reference H. Vertical axis shows new accuracy change.",11,hint)
    label(.045,.052,"深色菱形为全部流的均值。相同结果可能重叠，保留沿用 H 的流。右图底色表示旧分不降且新分上升。",
          "Diamond shows the overall mean. Points may overlap, including unchanged streams. Shading shows old held and new improved.",10,hint)
    limits=np.max(np.abs(np.array([p[1:] for p in points])),axis=0)
    for a,(ax,k) in enumerate(zip(axes,(1,3))):
        span=1.18*max(limits[k-1],.2)
        ax.set_xlim((min(-.1*span,min(r[k] for r in points)-.12*span),span) if not a else (-span,span))
        ax.set_ylim(-max(1.15*limits[1],.5),max(1.15*limits[1],.5))
        if a:
            ax.axvspan(0,span,ymin=.5,ymax=1,color="#e3f4ed",zorder=-5)
        ax.grid(color=pale,lw=.7)
        ax.set_axisbelow(True)
        ax.axvline(0,color="#7c94a7",lw=1.)
        ax.axhline(0,color="#7c94a7",lw=1.)
        for kind,color,marker,title in [("cnn","#0a8094","o","ResNet-18"),("transformer",amber,"^","DeiT-Tiny"),
                                       ("language","#7256ae","s","Qwen LoRA")]:
            part=[r for r in points if r[0]==kind]
            ax.scatter([r[k] for r in part],[r[2] for r in part],s=48,color=color,marker=marker,
                       edgecolors="white",linewidths=.65,alpha=.82,label=title,zorder=5)
        ax.scatter(np.mean([r[k] for r in points]),np.mean([r[2] for r in points]),
                   s=82,marker="D",color=ink,edgecolors="white",linewidths=1.2,zorder=6)
        ax.set_xlabel(t("新开发集联合损伤下降量 × 100","Reduction in decision bound Q × 100") if not a
                      else t("旧任务变化（百分点）","Old accuracy change (points)"),color=ink,fontsize=11,labelpad=7)
        ax.tick_params(colors=hint,labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(t("新任务变化（百分点）","New accuracy change (points)"),color=ink,fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.083),ncols=3,
               frameon=False,fontsize=10,labelcolor=ink)
    fig.savefig(root/"response.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    render()
