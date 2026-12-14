"""Paired development estimates; no smoothing or truncation of losses."""
from pathlib import Path
import runpy
import numpy as np

g=runpy.run_path(str(Path.cwd().parent/"transfer_competition_v160"/"plot.py"))
read,plt,t=g["read"],g["plt"],g["t"]
main=g["main"]
name=g["cfg"]["version"]
fmt=runpy.run_path(str(Path(__file__).with_name("tables.py")))["fmt"]


def comparisons():
    m=["vision","cnn","transformer","language"]
    captions=t(["视觉等权","ResNet-18","DeiT-Tiny","Qwen LoRA"],["Vision","ResNet-18","DeiT-Tiny","Qwen LoRA"])
    records={(r["group"],r["reference"],r["metric"]):r for r in read("effects") if r["arm"]==main}
    fig=plt.figure(figsize=(13.2,8.3))
    g["heading"](fig,t("减少遗忘与保护新任务能否同时做到","Can new-task accuracy improve without losing retention?"),
        t(f"{name} 减参照    /    两任务开发集    /    点为均值，线段为 95% 配对重抽区间    /    单位为百分点",
          f"{name} minus reference    /    Development data    /    Means and paired 95% intervals in points"))
    titles=t(["最终旧分","最终新分","旧新均分"],["Final old","Final new","Average"])
    for r,ref in enumerate(("plain","base")):
        fig.text(.04,.697-r*.337,"v160e" if not r else t("普通训练","Base"),color=g["muted"],size=11)
        for j,key in enumerate(("old","new","avg")):
            ax=fig.add_axes([.219+.256*j,.538-.337*r,.232,.222])
            if not r:
                ax.set_title(titles[j],pad=12)
            values=[[float(records[model,ref,key][s]) for s in ("lo","delta","hi")] for model in m]
            span=max(.25,max(abs(v) for row in values for v in row))*1.10
            ax.set_xlim(-span,1.8*span)
            ax.set_ylim(3.5,-.5)
            ax.set_yticks([])
            ax.tick_params(length=0,labelsize=9,pad=4)
            ax.axvspan(0,span,color="#edf7f4")
            ax.axvline(0,color=g["muted"],lw=.85)
            for i,(l,x,u) in enumerate(values):
                color=g["green"] if x>=0 else g["red"]
                if not j:
                    ax.text(-.07,i,captions[i],transform=ax.get_yaxis_transform(),ha="right",va="center",size=9.6)
                ax.plot([l,u],[i,i],color=color,lw=2)
                ax.plot([l,u],[i,i],"|",ms=6,color=color)
                ax.plot(x,i,"o",ms=7,mec="white",color=color)
                ax.text(.993,i,fmt(x,True).replace("−","-"),ha="right",va="center",transform=ax.get_yaxis_transform(),
                        fontsize=10,color=color,fontfamily="DejaVu Sans",weight="bold" if not i else "normal")
    fig.text(.047,.091,t("普通训练在图像为 Adam，在语言为 AdamW。各列区间独立缩放。三项均为越高越好。",
        "The base is Adam for vision and AdamW for language. Each panel has a separate scale. Higher is better."),color=g["muted"])
    fig.text(.047,.044,t("视觉按同一类序下的两种图像模型等权。语言使用完整词表。所有差值均包含回退。",
        "Vision averages the two image models per order. Language uses the full vocabulary. All fallbacks included."),color=g["muted"])
    g["save"](fig,"comparison")


def frontier():
    rows=[r for r in read("paired") if r["group"]=="vision" and r["arm"]==main and r["reference"]=="plain"]
    dots=[r for r in read("recovery") if r["group"]=="vision"]
    fig=plt.figure(figsize=(13,6.7))
    g["heading"](fig,t("每个类序上保留了多少旧分、找回多少新分","Old and new accuracy by class order"),
        t(f"视觉等权    /    {name} 相对 v160e    /    准确率变化为百分点",
          f"Vision average    /    {name} versus v160e    /    Changes in percentage points"))
    ax=fig.add_axes([.092,.25,.333,.478])
    ax.set_title(t("同一组的旧分与新分变化","Old versus new, paired"),pad=13)
    a,b=[np.array([float(r[k]) for r in rows]) for k in ("old","new")]
    span=1.13*max(.5,np.abs(a).max(),np.abs(b).max())
    ax.fill_between([0,span],0,span,color="#e6f5ed")
    ax.set(xlim=(-span,span),ylim=(-span,span),xlabel=t("旧分差","Old change"),ylabel=t("新分差","New change"))
    ax.axhline(0,color=g["muted"],lw=.8)
    ax.axvline(0,color=g["muted"],lw=.8)
    ax.plot([-span,span],[span,-span],ls="--",lw=.8,color="#b3c3cd")
    ax.scatter(a,b,s=48,alpha=.8,ec="white",fc=g["blue"])
    ax.scatter(a.mean(),b.mean(),s=89,marker="D",ec="white",fc=g["green"])
    ax.tick_params(length=0,pad=5)
    x=fig.add_axes([.578,.25,.337,.478])
    x.set_title(t("各方案相对普通训练的表现","Mean changes versus Adam"),pad=13)
    x.axvline(0,color=g["muted"],lw=.8)
    x.set_ylim(len(dots)-.5,-.5)
    x.set_yticks(range(len(dots)),labels=[name if r["arm"]==main else ("v160e" if r["arm"]=="plain" else r["arm"]) for r in dots])
    x.tick_params(length=0,pad=5,labelsize=9.5)
    for j,(key,label,col,sign) in enumerate((("less_forget",t("旧分差","Old"),g["blue"],1),("new_cost",t("新分差","New"),g["red"],-1))):
        x.barh(np.arange(len(dots))+(j-.5)*.32,[float(r[key])*sign for r in dots],height=.29,label=label,color=col)
    x.legend(loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.54,-.074))
    fig.text(.048,.055,t("每个圆点对应一个类序与种子，菱形为均值。左图浅绿区域对应两项都提高，虚线表示旧新均分不变。",
        "Each circle is one paired order, the diamond is the mean. Both improve in green. The dashed line marks unchanged average."),color=g["muted"])
    g["save"](fig,"orders")


if __name__=="__main__":
    comparisons()
    frontier()
