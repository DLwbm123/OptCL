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
    order=sorted((r for r in tabledata if r["arm"]=="consensus"),key=lambda r:
                 (list(labels).index(r["kind"]),int(r["order"])))
    names=[labels[r["kind"]]+"    "+r["order"] for r in order]
    names.extend([t("首批均值","First"),t("复核均值","Repeat"),t("全部均值","All")])
    def values(row):
        b=records[row["i"],"pool"]
        main=[float(row["delta_"+k]) for k in ("risk_cross","check_cross","new_cross","old","new","avg")]
        change=[float(row[k])-float(b[k]) for k in ("new_cross","avg")]
        return main+change
    x=np.asarray([values(r) for r in order])
    extras=[x[[i for i,r in enumerate(order) if r["cohort"]==c]].mean(axis=0)
            for c in ("first","repeat")]
    x=np.vstack([x,*extras,x.mean(axis=0)])
    fig=plt.figure(figsize=(13.2,9.2),facecolor="white")
    spec=fig.add_gridspec(1,3,width_ratios=(3.,3.,2.2),left=.165,right=.977,bottom=.094,top=.797,wspace=.11)
    axes=[fig.add_subplot(spec[j]) for j in range(3)]
    ink="#14354b"
    fig.text(.025,.938,t("跨任务竞争的改善能否迁移到新样本？","Does the correction transfer to unseen examples?"),
             size=19,weight="bold",color=ink)
    fig.text(.025,.896,t("两批独立类序   /   18 条配对开发流   /   准确率变化，单位为百分点",
                       "Two independent cohorts   /   18 paired development streams   /   Changes in percentage points"),
             size=11,color="#486174")
    sections=[
        (x[:,:3],t("跨组正确率相对普通训练","Cross-group vs. base"),
            [t("选向 A","Source A"),t("独立 B","Held B"),t("开发 D","Dev D")]),
        (x[:,3:6],t("完整准确率相对普通训练","Full accuracy vs. base"),
            [t("旧任务","Old"),t("新任务","New"),t("均分","Mean")]),
        (x[:,6:],t("相对未校准对照","vs. uncorrected"),
            [t("开发 D 跨组","Dev cross"),t("均分","Mean")])]
    cm=LinearSegmentedColormap.from_list("change",["#AE472E","#F8DFC7","#F5F7F8","#B6DFD9","#096E76"])
    # Use the same scale for all percentage-point columns. Saturation is capped for legibility.
    for j,(a,(data,title,cols)) in enumerate(zip(axes,sections)):
        a.imshow(data,cmap=cm,vmin=-4.,vmax=4.,aspect="auto",interpolation="nearest")
        a.set_title(title,fontsize=12,pad=34,weight="bold",color=ink)
        a.xaxis.tick_top()
        a.set_xticks(range(len(cols)),cols,fontsize=10)
        a.set_yticks(range(len(names)),names if j==0 else [""]*len(names),fontsize=10)
        a.tick_params(length=0,pad=7,labelcolor=ink)
        for (r,c),v in np.ndenumerate(data):
            a.text(c,r,f"{v:+.2f}" if abs(v)>.00001 else "0.00",color="white" if abs(v)>3.25 else ink,
                   ha="center",va="center",size=10,weight="bold" if r>=18 else "normal")
        for y in (2.5,5.5,8.5,11.5,14.5,17.5,19.5):
            a.axhline(y,color="white",lw=3 if y in (5.5,11.5,17.5) else 1.25)
        for edge in a.spines.values():
            edge.set_visible(False)
    fig.text(.028,.034,t("青色表示增加，橙色表示下降，颜色在正负 4 点处饱和。未校准对照采用相同的两份样本，直接平均跨组收益。",
        "Teal is positive and orange negative. Color saturates at ±4 points. The control averages both halves without calibration."),
        fontsize=10,color="#486174")
    fig.savefig(out/"transfer.png",dpi=136)
    plt.close(fig)


if __name__=="__main__":
    render()
