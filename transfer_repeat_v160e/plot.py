"""Show independent estimates against the partner run, with both models separate."""
import runpy
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[1]/"transfer_competition_v160"
g=runpy.run_path(str(base/"plot.py"))
read,plt,t=g["read"],g["plt"],g["t"]


def partners(ref,label,filename):
    conf={(r["group"],r["metric"]):r for r in read("effects") if r["reference"]==ref}
    fig=plt.figure(figsize=(13,6.8))
    g["heading"](fig,t(f"在新类序上与 {label} 配对比较",f"Paired differences against {label} on new class orders"),
        t(f"CIFAR-100    /    10 + 10 类    /    12 组开发类序与种子    /    v160e 减 {label}，单位为百分点",
          f"CIFAR-100    /    10 + 10 classes    /    12 new development orders    /    v160e minus {label}, in points"))
    fields=["forget","old","new","avg"]
    labels=t(["旧分降幅 ↓","最终旧分 ↑","最终新分 ↑","旧新均分 ↑"],
             ["Old drop ↓","Final old ↑","Final new ↑","Average ↑"])
    models=["vision","cnn","transformer"]
    captions=t(["视觉等权","ResNet-18","DeiT-Tiny"],["Vision","ResNet-18","DeiT-Tiny"])
    values=lambda m,k:[float(conf[m,k][s]) for s in ("lo","delta","hi")]
    for j,(key,title) in enumerate(zip(fields,labels)):
        ax=fig.add_axes([.151+j*.209,.295,.186,.388])
        ax.set_title(title,pad=17,size=12)
        span=max(1.,max(abs(x) for m in models for x in values(m,key)))*1.15
        ax.set_xlim(-span,span)
        ax.set_ylim(2.62,-.61)
        good=-1 if key=="forget" else 1
        ax.axvspan(min(0,good*span),max(0,good*span),color="#eef8f3")
        ax.axvline(0,color=g["muted"],lw=.8)
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.set_yticks([])
        for i,m in enumerate(models):
            a,v,b=values(m,key)
            color=g["green"] if good*v>0 else g["red"]
            if not j:
                ax.text(-.08,i,captions[i],transform=ax.get_yaxis_transform(),ha="right",va="center",size=10)
            ax.plot([a,b],[i+.065]*2,color=color,lw=2)
            ax.plot([a,b],[i+.065]*2,"|",ms=6,color=color)
            ax.plot(v,i+.065,"o",color=color,mec="white",ms=8)
            x=np.clip(v,-.66*span,.66*span)
            ax.text(x,i-.19,f"{v:+.2f}",color=color,va="center",ha="center",fontfamily="DejaVu Sans",size=9.5,
                    weight="bold" if not i else "normal")
    fig.text(.048,.153,t("浅绿区域表示 v160e 占优。旧分降幅越小越好，其余三项越高越好。各列使用独立横轴。",
        "Green bands favor v160e. Smaller is better for the old-task drop. Other metrics favor larger values. Scales differ."),color=g["muted"])
    fig.text(.048,.087,t("圆点为均值，线段为配对重抽 20,000 次的 95% 区间。视觉等权每次同时抽取同一类序的两个模型。",
        "Points are means. Lines show paired bootstrap intervals from 20,000 draws. Vision resamples models together by order."),color=g["muted"])
    g["save"](fig,filename)


if __name__=="__main__":
    g["comparison"]()
    g["diagnostics"]()
    partners("fogo","FOGO","paired")
    partners("base","Adam","paired_base")
