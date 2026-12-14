"""Per-stream changes. Positive numbers always favor the boundary-controlled solution."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.colors import LinearSegmentedColormap


def render(root=Path(__file__).resolve().parent):
    cfg=json.loads((root/"lock.json").read_text())
    output=root/"results"
    families={f.name for f in fonts.fontManager.ttflist}
    font=next((s for s in ["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC"]
               if s in families),None)
    if font:
        plt.rcParams["font.family"]=[font,"DejaVu Sans"]
    def t(zh,en):
        return zh if font else en
    with (output/"finite.csv").open() as fp:
        data={(r["i"],r["arm"]):r for r in csv.DictReader(fp)}
    main,ref=cfg["gate"]["primary"],cfg["gate"]["reference"]
    model={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
    cases=sorted([r for (i,a),r in data.items() if a==main],
                 key=lambda r:(list(model).index(r["kind"]),int(r["order"])))
    def values(r):
        baseline=data[r["i"],ref]
        def gain(k):
            return float(r[k])-float(baseline[k])
        return [-gain(p+"_"+k) for k in ("boundary","lost") for p in ("risk","check","new")]+[
                gain(k) for k in ("old","new","avg")]
    arr=np.asarray([values(r) for r in cases])
    names=[model[r["kind"]]+"   "+r["order"] for r in cases]
    averages=[arr[[i for i,r in enumerate(cases) if r["cohort"]==c]].mean(axis=0) for c in cfg["cohorts"]]
    names.extend([t("首批","First"),t("复核","Repeat"),t("全部","All")])
    x=np.vstack([arr,*averages,arr.mean(axis=0)])
    fig=plt.figure(figsize=(13.4,9.5),facecolor="white")
    grid=fig.add_gridspec(1,3,left=.175,right=.972,top=.8,bottom=.107,wspace=.1)
    ink="#15344d"
    fig.text(.04,.938,t("直接约束分类边界后，保护能否迁移到新样本？","Does direct margin protection transfer to new samples?"),
             size=18,weight="bold",color=ink)
    fig.text(.04,.891,t("相对同一训练终点的 v158c 双约束方案   /   正数均为改善   /   每行一条配对流",
                       "Paired against the v158c dual-floor solution   /   Positive favors the new method   /   One row per stream"),
             size=11,color="#466176")
    panels=[t("选向 A","Source A"),t("独立 B","Held B"),t("开发 D","Dev D")]
    info=[(t("损伤上界减少量 × 100","Drop in bound × 100"),panels,5.),
          (t("少翻错（百分点）","Fewer reversals (points)"),panels,2.),
          (t("完整准确率差（百分点）","Full accuracy (points)"),
           [t("旧任务","Old"),t("新任务","New"),t("均分","Mean")],2.)]
    cmap=LinearSegmentedColormap.from_list("flow",["#9c391c","#f5d6bf","#f5f7f9","#acdedb","#076e71"])
    ends=np.cumsum([sum(r["kind"]==k for r in cases) for k in model])
    for j,(title,cols,scale) in enumerate(info):
        ax=fig.add_subplot(grid[j])
        mat=x[:,3*j:3*j+3]
        ax.imshow(mat,aspect="auto",vmin=-scale,vmax=scale,cmap=cmap,interpolation="nearest")
        ax.set_title(title,fontsize=12,pad=34,color=ink,weight="bold")
        ax.xaxis.tick_top()
        ax.set_xticks(range(3),cols,fontsize=10)
        ax.set_yticks(range(len(names)),names if not j else [""]*len(names),fontsize=10)
        ax.tick_params(length=0,pad=7,labelcolor=ink)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for cut in list(ends)+[len(names)-1]:
            ax.axhline(cut-.5,color="white",lw=3)
        for (r,c),v in np.ndenumerate(mat):
            ax.text(c,r,f"{v:+.2f}" if abs(v)>=.005 else "0.00",size=9.5,
                    ha="center",va="center",color="white" if abs(v)>scale*.83 else ink,
                    weight="bold" if r>=len(cases) else "normal")
    fig.text(.04,.04,t("青色表示改善，橙色表示变差。上界颜色在 ±5 饱和，准确率在 ±2 点饱和。完整准确率还取决于原本答错后纠正的样本。",
        "Teal indicates improvement and orange indicates deterioration. Color limits are ±5 for bounds and ±2 for accuracy. Full accuracy also counts corrections."),
        size=10,color="#466176")
    fig.savefig(output/"boundary.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    render()
