"""Human-readable intervals for the fixed comparisons to the original v160."""
from pathlib import Path
import runpy
import csv

base=Path(__file__).resolve().parents[1]/"transfer_competition_v160"
g=runpy.run_path(str(base/"plot.py"))
plt,t,read=g["plt"],g["t"],g["read"]


def differences():
    conf={(r["group"],r["reference"],r["metric"]):r for r in read("increment") if r["arm"]=="stable"}
    models=["vision","cnn","transformer","language"]
    labels=t(["视觉等权","ResNet-18","DeiT-Tiny","Qwen LoRA"],["Vision","ResNet-18","DeiT-Tiny","Qwen LoRA"])
    fig=plt.figure(figsize=(12.9,5.9))
    g["heading"](fig,t("按跨样本一致性分配旋转幅度后的变化","Changes with sample-consistent rotation budgets"),
        t("同一条训练轨迹，v160c 减 v160。单位为百分点，正值表示 v160c 更高。",
          "v160c minus v160 on each matched training trajectory. Positive favors v160c, in percentage points."))
    for j,(metric,title) in enumerate(zip(("old","new","avg"),t(["旧任务","新任务","旧新均分"],["Final old","Final new","Average"]))):
        ax=fig.add_axes([.164+.28*j,.292,.246,.395])
        ax.set_title(title,pad=12)
        values=[[float(conf[m,"bridge",metric][k]) for k in ("lo","delta","hi")] for m in models]
        span=max(1.,max(abs(z) for x in values for z in x))*1.12
        ax.set_xlim(-span,1.63*span)
        ax.set_ylim(3.5,-.5)
        ax.set_yticks([])
        ax.tick_params(length=0,pad=7)
        ax.axvspan(0,span,color="#edf8f4")
        ax.axvline(0,color=g["muted"],lw=.8)
        for i,(a,m,b) in enumerate(values):
            color=g["green"] if m>=0 else g["red"]
            row=ax.get_yaxis_transform()
            if not j:
                ax.text(-.09,i,labels[i],transform=row,ha="right",va="center")
            ax.plot([a,b],[i,i],color=color,lw=2)
            ax.plot([a,b],[i,i],"|",ms=6,color=color)
            ax.plot(m,i,"o",color=color,mec="white",ms=7)
            ax.text(.99,i,f"{m:+.2f}",transform=row,ha="right",va="center",
                    color=color,fontfamily="DejaVu Sans",weight="bold")
    fig.text(.048,.115,t("圆点为 12 个配对类序上的均值，线段为类序重抽 20,000 次的 95% 百分位区间。各列坐标范围独立。",
        "Means over 12 paired orders and 95% bootstrap intervals from 20,000 draws. Each panel has its own scale."),color=g["muted"])
    fig.text(.048,.056,t("视觉类序同时重抽两个图像模型。语言按完整词表计分。所有结果来自两任务开发集。",
        "Vision uses the same draw for both models. Language scores the full vocabulary. All scores are development results."),color=g["muted"])
    g["save"](fig,"increment")


if __name__=="__main__":
    g["comparison"]()
    differences()
