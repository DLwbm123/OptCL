"""Show the transfer gap and exact paired differences, with no pooling of sample counts."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.colors import LinearSegmentedColormap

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
    labels={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
    tabledata=table("paired")
    records={(r["i"],r["arm"]):r for r in tabledata}
    order=sorted((r for r in tabledata if r["arm"]=="exchange"),key=lambda r:
                 (list(labels).index(r["kind"]),int(r["order"])))
    names=[labels[r["kind"]]+"    "+r["order"] for r in order]
    names.extend([t("首批均值","First"),t("复核均值","Repeat"),t("全部均值","All")])
    def values(row):
        b=records[row["i"],"pool"]
        released,restored=[float(row[k])*100. for k in ("release","restore")]
        assert float(b["teacher_gain"])>0.
        keep=100.*float(row["teacher_gain"])/float(b["teacher_gain"])
        rel=[float(row[k])-float(b[k]) for k in ("old","new_cross","new","avg")]
        main=[float(row["delta_"+k]) for k in ("old","new","avg")]
        return [released,restored,keep]+rel+main
    x=np.asarray([values(r) for r in order])
    extras=[x[[i for i,r in enumerate(order) if r["cohort"]==c]].mean(axis=0)
            for c in ("first","repeat")]
    x=np.vstack([x,*extras,x.mean(axis=0)])
    fig=plt.figure(figsize=(14.5,9.6),facecolor="white")
    spec=fig.add_gridspec(1,3,width_ratios=(3.1,4.,3.),left=.165,right=.977,bottom=.103,top=.801,wspace=.105)
    axes=[fig.add_subplot(spec[j]) for j in range(3)]
    ink="#15324d"
    fig.text(.025,.94,t("保住旧教师预测收益，实际准确率会怎样变化？","What happens when predicted old-task gains are preserved?"),
             size=19,weight="bold",color=ink)
    fig.text(.025,.898,t("v158    /    18 条配对开发流    /    同一终点内比较    /    准确率差值以百分点计",
                       "v158   /   18 paired development streams   /   Same endpoint within each comparison   /   Accuracy changes in points"),
             size=11,color="#496578")
    sections=[
        (x[:,:3],t("教师预测收益（%）","Teacher gains (%)"),
            [t("释放","Released"),t("补回","Restored"),t("保留率","Kept")]),
        (x[:,3:7],t("相对两半平均方案 P","vs. pooled reference P"),
            [t("旧完整","Old"),t("新跨组 D","New cross D"),t("新完整","New"),t("均分","Mean")]),
        (x[:,7:],t("相对普通训练终点","vs. base"),
            [t("旧完整","Old"),t("新完整","New"),t("均分","Mean")])]
    cm=LinearSegmentedColormap.from_list("change",["#AA462F","#FADECA","#F4F7F9","#B2DEDB","#126C73"])
    for j,(a,(data,title,cols)) in enumerate(zip(axes,sections)):
        shade=data if j else np.zeros_like(data)
        a.imshow(shade,cmap=cm,vmin=-3.,vmax=3.,aspect="auto",interpolation="nearest")
        a.set_title(title,fontsize=12,pad=34,weight="bold",color=ink)
        a.xaxis.tick_top()
        a.set_xticks(range(len(cols)),cols,fontsize=10)
        a.set_yticks(range(len(names)),names if j==0 else [""]*len(names),fontsize=10)
        a.tick_params(length=0,pad=7,labelcolor=ink)
        for (r,c),v in np.ndenumerate(data):
            label=f"{v:.2f}" if not j else f"{v:+.2f}" if abs(v)>.00001 else "0.00"
            a.text(c,r,label,color="white" if abs(shade[r,c])>2.55 else ink,
                   ha="center",va="center",size=10,weight="bold" if r>=18 else "normal")
        for y in (2.5,5.5,8.5,11.5,14.5,17.5,19.5):
            a.axhline(y,color="white",lw=3 if y in (5.5,11.5,17.5) else 1.25)
        for edge in a.spines.values():
            edge.set_visible(False)
    fig.text(.025,.042,t("释放和补回以可行教师最大收益为分母，保留率以 P 的实际预测收益为分母。青色表示增加，橙色表示下降，颜色在正负 3 点处饱和。",
        "Released and restored use teacher capacity. Retention uses P's actual predicted gain. Teal is positive and orange negative. Colors saturate at ±3 points."),
        fontsize=10,color="#486174")
    fig.savefig(out/"exchange.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    render()
