"""Independent follow-up. A one-dimensional check of the common-radius hypothesis."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts
import numpy as np

out=Path(__file__).resolve().parent/"results"


def draw():
    families={f.name for f in fonts.fontManager.ttflist}
    font=next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","PingFang SC","Microsoft YaHei")
               if s in families),None)
    if font:
        plt.rcParams["font.family"]=[font,"DejaVu Sans"]
    def t(zh,en):
        return zh if font else en
    with (out/"paired.csv").open() as f:
        data=list(csv.DictReader(f))
    index={(r["i"],r["arm"]):r for r in data}
    names={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
    ids=[r["i"] for k in names for r in data if r["arm"]=="pool" and r["kind"]==k]
    labels=[names[index[i,"pool"]["kind"]]+"  "+index[i,"pool"]["order"] for i in ids]
    fig,axes=plt.subplots(1,3,figsize=(13.5,6.8),gridspec_kw={"width_ratios":[1,1,1.]},sharey=True)
    fig.subplots_adjust(left=.153,right=.955,bottom=.202,top=.78,wspace=.21)
    fig.text(.027,.93,t("配平矩阵改动后，较保守的方向还能改善跨组竞争吗？",
                        "Does the lower envelope transfer at the same per-matrix radius?"),
             fontsize=17,color="#15354B",weight="bold")
    fig.text(.027,.856,t("九条全新开发流  /  逐平面取低值减两半平均  /  正值表示取低值更好",
             "Fresh streams  /  Lower envelope minus pooled estimate  /  Positive values favor the envelope"),
             fontsize=11,color="#53636E")
    metrics=[("new_linear",t("开发集一阶下降比例","First-order gain fraction")),
             ("new_loss_gain",t("开发集实际损失下降量","Measured loss reduction")),
             ("new_cross",t("跨组正确率变化（百分点）","Cross-group accuracy (points)"))]
    options=[("",t("原始幅度","Original"),"o","#A45222"),("matched_",t("逐矩阵等幅","Matched"),"D","#00736E"),
             ("half_",t("等幅后减半","Half radius"),"^","#62528E")]
    y=np.arange(len(ids)+1)
    for j,(ax,(key,title)) in enumerate(zip(axes,metrics)):
        ax.axvline(0,color="#93A2A9",lw=1.,zorder=0)
        for q,(pre,label,marker,c) in enumerate(options):
            x=[float(index[i,pre+"worst"][key])-float(index[i,pre+"pool"][key]) for i in ids]
            x.append(sum(x)/len(x))
            ax.scatter(x,y+(q-1)*.22,s=38,color=c,marker=marker,edgecolors="white",linewidths=.5,
                       zorder=3,label=label)
        for u in [2.5,5.5,8.5]:
            ax.axhline(u,color="#DBE1E4",lw=1.)
        ax.set_title(title,color="#15354B",size=12,pad=12,weight="bold")
        ax.set_ylim(9.55,-.6)
        ax.set_yticks(y,labels+[t("均值","Mean")])
        ax.tick_params(length=0,pad=7,labelsize=9)
        ax.grid(axis="x",alpha=.18)
        ax.spines[:].set_visible(False)
        ax.margins(x=.11)
        ax.locator_params(axis="x",nbins=5)
    axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=3,frameon=False,fontsize=10)
    fig.text(.04,.032,t("只比较未参与选向的开发样本。等幅和减半仅诊断方向，不参与候选选择。",
                       "Development samples never enter the optimizer. Both matched radii are diagnostics only."),
             fontsize=10,color="#53636E")
    fig.savefig(out/"matched.png",dpi=144)
    plt.close(fig)


if __name__=="__main__":
    draw()
