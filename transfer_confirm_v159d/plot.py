"""Class-order paired estimates with discovery shown separately."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager as fonts

out=Path(__file__).resolve().parent/"results"


def rows(name):
    with (out/(name+".csv")).open() as fp:
        return list(csv.DictReader(fp))


def fmt(x):
    return f"{x:+.2f}".replace("-","−") if abs(x)>=.005 else "0.00"


def build():
    families={f.name for f in fonts.fontManager.ttflist}
    zh=next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC")
             if s in families),None)
    if zh:
        plt.rcParams["font.family"]=[zh,"DejaVu Sans"]
    def t(a,b):
        return a if zh else b
    ink,muted,teal,amber,light="#133750","#526f81","#017970","#b04c2d","#dbe8eb"
    h="integer_repair"
    point={(r["against"],r["model"],r["metric"]):r for r in rows("sensitivity")}
    before=next(r for r in rows("replication") if r["stage"]=="discovery" and r["model"]=="all" and r["against"]==h)
    display=[
        ("all",None,t("探索阶段  ·  18 条","Discovery  ·  18")),
        ("all",h,t("独立复核  ·  36 条","Replication  ·  36")),
        ("cnn",h,"ResNet-18"),
        ("transformer",h,"DeiT-Tiny"),
        ("language",h,"Qwen LoRA"),
        ("all","protected",t("相对事后教师筛选","vs. teacher screen")),
        ("all","net",t("相对单独净上界","vs. net alone")),
        ("all","cross_entropy",t("相对完整交叉熵","vs. cross-entropy")),
        ("all","joint_ce",t("相对联合交叉熵","vs. joint CE")),
        ("all","joint",t("相对联合边界扰动","vs. joint perturbation"))]
    fig=plt.figure(figsize=(13.6,8.6),facecolor="white")
    fig.text(.041,.918,t("净错误上界与教师联合求解的独立复核","Independent replication of joint net-error and teacher descent"),
             color=ink,fontsize=19,weight="bold")
    fig.text(.041,.858,t("上五行与同一训练轨迹上的 v158c 方案 H 比较，下五行使用行名中的对照。正值表示联合方案较好。",
        "First five rows compare with v158c (H). Remaining rows name each reference. Positive values favor joint net-error descent."),
         color=muted,fontsize=11)
    keys=["old","new","avg"]
    titles=t(["旧任务准确率差","新任务准确率差","两任务均分差"],["Old accuracy","New accuracy","Average"])
    def entry(key,m,against):
        if against is None:
            return float(before[key]),None,None
        r=point[against,m,key]
        return tuple(float(r[name]) for name in ("estimate","lo","hi"))
    scale=max(.12,max(abs(x) for k in keys for m,a,_ in display for x in entry(k,m,a) if x is not None))
    for column,key in enumerate(keys):
        ax=fig.add_axes([.204+.26*column,.21,.225,.565])
        ax.set_xlim(-scale*1.08,scale*1.55)
        ax.set_ylim(len(display)-.5,-.5)
        ax.set_yticks([])
        ax.set_xticks([-scale*.8,0.,scale*.8],labels=[fmt(-scale*.8),"0",fmt(scale*.8)])
        ax.tick_params(axis="x",length=0,pad=9,colors=muted,labelsize=9.5)
        ax.set_title(titles[column],color=ink,weight="bold",pad=12,fontsize=12)
        ax.axhspan(.5,1.5,color="#eaf5f3")
        ax.axvline(0.,color="#819ead",lw=1.)
        for j in range(len(display)+1):
            ax.axhline(j-.5,color=muted if j==5 else light,lw=1.1 if j==5 else .75)
        for j,(model,ref,name) in enumerate(display):
            y,a,b=entry(key,model,ref)
            color=muted if not j else (teal if y>=0 else amber)
            if a is not None:
                ax.plot([a,b],[j,j],color=color,lw=1.8)
                ax.plot([a,b],[j,j],"|",ms=6,color=color)
            ax.plot(y,j,"D" if j<=1 else "o",ms=7.5 if j<=1 else 6.,color=color,mec="white",mew=.6)
            ax.text(.986,j,fmt(y),transform=ax.get_yaxis_transform(),va="center",ha="right",
                    color=color,fontsize=10.5,weight="bold" if j==1 else "normal")
            if not column:
                ax.text(-.045,j,name,transform=ax.get_yaxis_transform(),ha="right",va="center",
                        color=ink if j else muted,fontsize=10.5,weight="bold" if j==1 else "normal")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(.042,.118,t("数值为百分点。圆点和菱形为均值。线段表示按 12 组类序与种子配对重抽 20,000 次的 95% 百分位区间。",
         "Points show means in percentage points. Intervals span the central 95% of 20,000 paired resamples of the 12 orders."),fontsize=10.5,color=muted)
    fig.text(.042,.07,t("探索阶段用于提出假设，未纳入复核估计。每次共同抽取该类序下三个模型的结果。区间只描述开发集的波动。",
         "Discovery did not enter the estimate. The three models move together in each resample. Intervals describe development variability only."),
         fontsize=10.5,color=muted)
    fig.savefig(out/"confirmation.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    build()
