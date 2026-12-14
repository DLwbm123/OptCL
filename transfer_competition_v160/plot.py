"""Figures from paired aggregate records. Use from the study directory."""
from pathlib import Path
import json
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager
import numpy as np

out=Path.cwd()/"results"
cfg=json.loads(Path("lock.json").read_text())
main=cfg["gate"]["primary"]
J="joint_net"
available={f.name for f in font_manager.fontManager.ttflist}
font=next((f for f in ("Hiragino Sans GB","Noto Sans CJK SC","PingFang SC","Microsoft YaHei") if f in available),None)
if font:
    plt.rcParams["font.family"]=[font,"DejaVu Sans"]
ink="#18364d"
muted="#526b7d"
green="#007661"
red="#b14b33"
blue="#2364ae"
light="#dce6ee"
colours=dict(cnn=green,transformer=blue,language="#955576")
labels=dict(cnn="ResNet-18",transformer="DeiT-Tiny",language="Qwen LoRA")
plt.rcParams.update({"axes.edgecolor":light,"axes.labelcolor":muted,"xtick.color":muted,
                     "ytick.color":muted,"text.color":ink,"axes.titlecolor":ink,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})


def t(a,b):
    return a if font else b


def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def heading(fig,a,b):
    fig.text(.047,.922,a,size=19)
    fig.text(.048,.854,b,size=11,color=muted)


def save(fig,name):
    fig.savefig(out/(name+".png"),dpi=144,facecolor="white")
    plt.close(fig)


def comparison():
    means={(r["group"],r["arm"]):r for r in read("summary")}
    data=[r for r in read("by_order") if r["arm"]==main and r["reference"]==J and r["group"]=="vision"]
    if ("vision","fogo") not in means:
        return
    n=len(data)
    fig=plt.figure(figsize=(13,6.5))
    heading(fig,t("旧任务保留与新任务表现","Old-task retention and new-task performance"),
            t(f"CIFAR-100   /   10 + 10 类   /   {n} 组类序与种子   /   ResNet-18 和 DeiT-Tiny 等权",
              f"CIFAR-100   /   10 + 10 classes   /   {n} matched orders   /   equal model weight"))
    names=["fogo",J,main]
    palette=[muted,blue,green]
    aliases=["FOGO","v159d",cfg.get("version","v160")]
    for j,(key,title) in enumerate(zip(["forget","new"],t(["旧分降幅 ↓","最终新分 ↑"],["Old drop ↓","Final new ↑"]))):
        ax=fig.add_axes([.115,.535-.285*j,.315,.198])
        vals=[float(means["vision",x][key]) for x in names]
        ax.barh(range(3),vals,color=palette,height=.61)
        ax.set_xlim(0,max(vals)*1.29)
        ax.set_yticks(range(3),labels=aliases)
        ax.tick_params(length=0,pad=7)
        ax.set_xticks([])
        ax.set_ylim(2.6,-.6)
        for y,v in enumerate(vals):
            ax.text(v+.02*max(vals),y,f"{v+1.e-10:.2f}",va="center",size=11,color=palette[y])
        ax.set_title(title,loc="left",size=12,pad=7)
    ax=fig.add_axes([.54,.255,.41,.474])
    ax.set_title(t("同类序上相对 v159d 的变化","Changes from v159d per paired order"),size=12,pad=10)
    x,y=[np.array([float(row[k]) for row in data]) for k in ("old","new")]
    scale=max(1.,np.abs(x).max(),np.abs(y).max())*1.14
    ax.set_xlim(-scale,scale)
    ax.set_ylim(-scale,scale)
    ax.fill_between([0,scale],0,scale,color="#edf8f3")
    ax.axhline(0,color=muted,lw=.9)
    ax.axvline(0,color=muted,lw=.9)
    ax.plot([-scale,scale],[scale,-scale],ls="--",lw=.8,color="#94adbf")
    ax.scatter(x,y,s=52,facecolor=blue,ec="white",alpha=.74)
    ax.scatter(x.mean(),y.mean(),s=105,marker="D",facecolor=green,ec="white",lw=1.2)
    ax.set_xlabel(t("最终旧分差","Final old difference"),labelpad=4)
    ax.set_ylabel(t("最终新分差","Final new difference"))
    ax.tick_params(length=0,pad=5)
    fig.text(.048,.105,t("左图的降幅为第一任务初分减最终旧分。右图的圆点表示类序，菱形为均值，虚线表示旧新均分不变。",
             "Old drop is initial minus final old accuracy. Dots show orders, diamond the mean. Dashed line marks no change in average."),size=10,color=muted)
    fig.text(.048,.053,t("开发集准确率用百分数表示，变化量为百分点。右上区域表示同一组里旧分和新分都提高。",
             "Development accuracy in percent and differences in points. Upper right means both tasks improve."),size=10,color=muted)
    save(fig,"comparison")


def diagnostics():
    data=[r for r in read("actions") if r["arm"]==main]
    fig=plt.figure(figsize=(13,6.65))
    heading(fig,t("选向信号能否迁移到独立样本","Do the decision signals transfer to held-out inputs?"),
        t("每个点代表一个模型与类序的组合，所有差值均相对同一条轨迹的 v159d 终点。",
          "One point per model and order. All changes use the matched v159d endpoint as reference."))
    for i,(a,b,title,xlab,ylab) in enumerate([
        ("old_proxy","old_pressure",t("旧类输给新类的风险","Old-to-new competition risk"),
          t("压缩统计预测的损失变化","Predicted loss change"),t("旧开发集损失变化","Old development loss change")),
        ("a_delta","new",t("新任务准确率","New-task accuracy"),t("选向样本 A 的变化（点）","A change (points)"),
         t("新开发集变化（点）","New development change (points)"))]):
        ax=fig.add_axes([.09+.48*i,.28,.366,.45])
        ax.set_title(title,pad=10,size=12)
        ax.axvline(0,color="#8fa6b8",lw=.9)
        ax.axhline(0,color="#8fa6b8",lw=.9)
        for kind in labels:
            points=[r for r in data if r["kind"]==kind]
            ax.scatter([float(r[a]) for r in points],[float(r[b]) for r in points],s=46,
                fc=colours[kind],ec="white",alpha=.74,label=labels[kind],lw=.6)
        ax.tick_params(length=0,pad=5)
        ax.set_xlabel(xlab,labelpad=8)
        ax.set_ylabel(ylab,labelpad=7)
        if i==0:
            ax.set_xscale("symlog",linthresh=1.e-5)
            ticks=[-10.**i for i in range(2,-6,-1) if ax.get_xlim()[0]<=-10.**i]+[0.]
            ax.set_xticks(ticks,labels=[f"{v:.5f}".rstrip("0").rstrip(".") for v in ticks],
                          fontfamily="DejaVu Sans",fontsize=8.5)
            ax.set_xlabel(t("压缩统计预测的损失变化（对称对数轴）","Predicted loss change (symlog)"),labelpad=6)
            h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.105))
    fig.text(.048,.057,t("左图损失降低为好，右图准确率提高为好。回退到 v159d 的流也纳入统计，原点可能有重合。",
             "Lower loss is better on the left. Higher accuracy is better on the right. Fallbacks overlap at the origin."),size=10,color=muted)
    save(fig,"diagnostic")


if __name__=="__main__":
    comparison()
    diagnostics()
