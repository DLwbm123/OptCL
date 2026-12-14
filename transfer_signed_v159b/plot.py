"""Paired accuracy and the loss of calibration from bound to real error."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts
import numpy as np

here=Path(__file__).resolve().parent/"results"


def table(name):
    with (here/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def render():
    names={f.name for f in fonts.fontManager.ttflist}
    zh=next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC")
             if s in names),None)
    if zh:
        plt.rcParams["font.family"]=[zh,"DejaVu Sans"]
    def t(a,b):
        return a if zh else b
    ink="#153951"
    text="#486277"
    names=["integer_repair","boundary","tight","net","protected","cross_entropy"]
    labels=[t("v158c 起点 H","v158c start H"),t("原始边界 Q","Original Q"),t("收紧翻错上界","Tight"),
            t("加入纠正奖励","Net"),t("再检查教师损失","Teacher check"),t("完整交叉熵","Cross-entropy")]
    ref={r["arm"]:r for r in table("bounds") if r["group"]=="all"}
    b=ref["integer_repair"]
    values=lambda k:np.array([float(ref[a][k])-float(b[k]) for a in names])
    indicators=[-values("new_net"),-values("new_lost"),values("new_won"),values("new"),values("old"),values("avg")]
    titles=[t("净上界下降","Net bound"),t("少翻错","Fewer reversals"),t("多纠正","Recoveries"),
            t("新完整","New"),t("旧完整","Old"),t("均分","Average")]
    fig=plt.figure(figsize=(13.5,7.5),facecolor="white")
    axes=fig.subplots(1,6,sharey=True)
    fig.subplots_adjust(left=.17,right=.975,bottom=.22,top=.745,wspace=.14)
    fig.text(.042,.909,t("更紧的边界约束能否转化为真实准确率？","Do tighter constraints improve measured accuracy?"),
             size=18.5,weight="bold",color=ink)
    fig.text(.042,.848,t("18 条独立开发流   /   每个方案都与同一终点的 H 比较   /   正值表示改善",
        "18 development streams   /   Paired differences from H   /   Positive is better"),size=11,color=text)
    shared=max(.1,np.max(np.abs(indicators[1:])))
    for k,ax in enumerate(axes):
        ax.set_ylim(len(names)-.5,-.5)
        scale=max(.1,np.max(abs(indicators[k]))) if k==0 else shared
        ax.set_xlim(-1.8*scale,1.8*scale)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(titles[k],fontsize=11,color=ink,weight="bold",pad=13)
        ax.axvspan(-1.8*scale,1.8*scale,ymin=1.-4./6.,ymax=1.-3./6.,color="#edf5f7",zorder=0)
        for y in (0.5,1.5,2.5,3.5,4.5):
            ax.axhline(y,color="#d8e6ea",lw=.7)
        ax.axvline(0,color="#9fb8c0",lw=.8)
        for j,v in enumerate(indicators[k]):
            color="#097f78" if v>0 else "#aa4729"
            ax.barh(j,v,color=color,height=.22)
            val=f"{v:+.2f}" if abs(v)>=.005 else "0.00"
            d=1 if v>=-.005 else -1
            ax.text(v+d*.06*scale,j,val,ha="left" if d==1 else "right",va="center",color=ink,size=9.5,
                    weight="bold" if j==3 else "normal")
            if not k:
                ax.text(-.04,j,labels[j],ha="right",va="center",size=10.5,color=ink,weight="bold" if j==3 else "normal",
                        transform=ax.get_yaxis_transform())
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.043,.124,t("第一列在每个模型输出上使用相同的净错误上界，乘以 100，独立刻度。后五列共用刻度，单位为百分点。",
         "First column uses the same net-error bound times 100 at every output, on its own scale. Other columns share a scale in points."),size=10,color=text)
    fig.text(.043,.075,t("新开发集的“少翻错”与“多纠正”相加得到新完整准确率差。均分对旧、新完整准确率等权。显示值经四舍五入。",
         "Prevented reversals and recoveries sum to the change in new accuracy. The mean weights old and new equally. Values are rounded."),size=10,color=text)
    fig.savefig(here/"signed.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    render()
