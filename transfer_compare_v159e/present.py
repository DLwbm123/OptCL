"""Make a reproducible performance table and a visual summary of paired differences."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager as fonts
from matplotlib.patches import Rectangle

out=Path(__file__).resolve().parent/"results"
available={f.name for f in fonts.fontManager.ttflist}
font=next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC") if s in available),None)
if font:
    plt.rcParams["font.family"]=[font,"DejaVu Sans"]


def t(a,b):
    return a if font else b


def fmt(x,signed=False):
    value=Decimal(f"{x:.10f}").quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def load(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


models={"cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
labels={"base":"Adam","muon":"Muon","fogo":"FOGO","integer_repair":"OptCL v158c",
        "boundary":"OptCL v159","joint_net":"OptCL v159d"}
metrics=["initial","old","new","avg","forget"]
ink,hint,teal,rust,line="#17344e","#536d7f","#00705e","#aa4a2e","#d3e1e9"


def table():
    data={(r["group"],r["arm"]):r for r in load("summary")}
    fig=plt.figure(figsize=(14.1,10.1),facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.axis("off")
    def label(x,y,l,size=11,align="left",color=ink,bold=False):
        family=font if font and any("\u4e00"<=c<="\u9fff" for c in l) else "DejaVu Sans"
        ax.text(x,y,l,fontsize=size,color=color,ha=align,va="center",family=family,weight="bold" if bold else "normal")
    def band(y,height,color):
        ax.add_patch(Rectangle((.029,y-height/2),.942,height,fc=color,ec="none",zorder=-1))
    label(.035,.948,t("两任务持续学习  /  配对开发集结果","Two-task continual learning   /   paired development results"),19,bold=True)
    label(.036,.896,t("每个模型 12 组相同类序与种子，均值 ± 跨类序标准差。图像按已见 20 类，语言按完整词表计分。",
          "12 paired orders and seeds per model, mean ± SD. Vision uses all 20 classes. Language uses the full vocabulary."),11,color=hint)
    headers=t(["模型","方法","任务一初分 ↑","最终旧分 ↑","最终新分 ↑","旧新均分 ↑","旧分降幅 ↓"],
              ["Model","Method","Initial ↑","Final old ↑","Final new ↑","Average ↑","Old drop ↓"])
    xs=[.04,.178,.375,.506,.639,.772,.903]
    band(.835,.05,"#dfeefa")
    for j,title in enumerate(headers):
        label(xs[j],.835,title,11,align="left" if j<2 else "center",bold=True)
    markdown=["# 两任务配对开发集结果","",
        "每种模型 12 个类序与种子，均值 ± 样本标准差。准确率为百分数，旧分降幅为百分点。主读数为 joint_net。","",
        "|模型|方案|任务一初分|最终旧分|最终新分|旧新均分|旧分降幅|","|---|---|---:|---:|---:|---:|---:|"]
    y=.787
    row=.034
    for kind,name in models.items():
        valid=[key for key in labels if int(data[kind,key]["zero_initial"])==0]
        for j,key in enumerate(labels):
            r=data[kind,key]
            primary=key=="joint_net"
            note=int(r["zero_initial"])>0
            if primary:
                band(y,row,"#e6f5ee")
            elif note:
                band(y,row,"#fdf2e9")
            elif j%2==1:
                band(y,row,"#f5f8fb")
            if j==0:
                label(xs[0],y,name,11.5,bold=True)
                label(xs[0],y-row,"CLINC150" if kind=="language" else "CIFAR-100",9.5,color=hint)
            alias="AdamW" if key=="base" and kind=="language" else labels[key]
            alias+=(" *" if note else "")
            color=teal if primary else rust if note else ink
            label(xs[1],y,alias,11.3,color=color,bold=primary)
            cells=[name,alias.replace(" *"," †")]
            for col,metric in enumerate(metrics):
                val=float(r[metric])
                sd=float(r[metric+"_sd"])
                best=(min if metric=="forget" else max)(float(data[kind,x][metric]) for x in valid)
                winner=not note and abs(best-val)<1.e-8
                entry=f"{fmt(val)} ± {fmt(sd)}"
                label(xs[col+2],y,entry,10.5,"center",color,winner)
                cells.append("**"+entry+"**" if winner else entry)
            markdown.append("|"+"|".join(cells)+"|")
            y-=row
        ax.hlines(y+row/2,.029,.971,color=line,lw=1.0)
        y-=.009
    label(.037,.115,t("浅绿为预先指定的 v159d。每列加粗为该模型的最优均值。旧分降幅等于任务一初分减最终旧分，单位为百分点。",
        "Green marks the prespecified v159d. Bold marks column best per model. Old drop is initial minus final old accuracy, in points."),10,color=hint)
    label(.037,.076,t("* 标记至少一个首任务零分的迁移配置，列出实测值但不参与排名。所有结果均来自开发集。",
        "* At least one zero on task one. These transfer runs are shown but not ranked. All results are from development data."),10,color=hint)
    label(.037,.037,t("OptCL 在 Adam 或 AdamW 终点额外用 150 张新图或 120 条新文本选择旋转。所有方案都不回放旧输入。",
        "OptCL uses 150 extra new images or 120 texts to choose a rotation at the Adam or AdamW endpoint. No replay."),10,color=hint)
    markdown.extend(["","† 表示至少一个类序的任务一完整准确率为零，保留实测值，不参与排名。每列最优均值加粗。",
        "OptCL 在 Adam 或 AdamW 终点额外用 150 张新图或 120 条新文本选择旋转。所有方案都不回放旧输入。"])
    (out/"tables.md").write_text("\n".join(markdown)+"\n")
    fig.savefig(out/"comparison.png",dpi=145)
    plt.close(fig)


def pairs():
    data={(r["group"],r["reference"],r["metric"]):r for r in load("contrasts") if r["arm"]=="joint_net"}
    kinds=["vision","cnn","transformer"]
    names=t(["视觉等权","ResNet-18","DeiT-Tiny"],["Vision","ResNet-18","DeiT-Tiny"])
    keys=["old","new","avg"]
    results=[(k,r) for k in kinds for r in ("muon","fogo")]
    span=max(1.,max(abs(float(data[k,r,metric][e])) for metric in keys for k,r in results for e in ("lo","hi")))
    fig=plt.figure(figsize=(13.5,6.5),facecolor="white")
    fig.text(.04,.90,t("相同类序下，v159d 相对 Muon 和 FOGO 的变化",
                      "Paired changes for v159d relative to Muon and FOGO"),color=ink,fontsize=19,weight="bold")
    fig.text(.04,.824,t("CIFAR-100   /   十类加十类   /   正值表示 v159d 更高   /   单位为百分点",
                      "CIFAR-100   /   10 + 10 classes   /   Positive favors v159d   /   Percentage points"),color=hint,fontsize=11)
    for j,(metric,title) in enumerate(zip(keys,t(["最终旧分","最终新分","旧新均分"],["Final old","Final new","Average"]))):
        ax=fig.add_axes([.235+.25*j,.24,.222,.465])
        ax.set_ylim(5.5,-.5)
        ax.set_xlim(-1.06*span,span*1.72)
        ax.set_yticks([])
        tick=max(1,round(.82*span))
        ax.set_xticks([-tick,0,tick],labels=[f"−{tick:g}","0",f"+{tick:g}"])
        ax.tick_params(colors=hint,length=0,pad=9)
        ax.set_title(title,weight="bold",fontsize=12,color=ink,pad=10)
        ax.axvspan(0,span*1.075,color="#eef8f4")
        ax.axvline(0,color="#88a0b0",lw=.9)
        for n,(kind,ref) in enumerate(results):
            if n%2==0:
                ax.axhline(n-.5,color=line)
            if j==0:
                ax.text(-.05,n,labels[ref],color=ink,va="center",ha="right",transform=ax.get_yaxis_transform())
                if not n%2:
                    ax.text(-.88,n+.5,names[n//2],weight="bold",color=ink,va="center",transform=ax.get_yaxis_transform())
            z=data[kind,ref,metric]
            a,b,m=[float(z[f]) for f in ("lo","hi","delta")]
            c=teal if m>=0 else rust
            ax.plot([a,b],[n,n],color=c,lw=1.8)
            ax.plot([a,b],[n,n],"|",ms=6,color=c)
            ax.plot(m,n,"o" if ref=="muon" else "D",ms=6.5,mec="white",mew=.6,color=c)
            ax.text(.99,n,fmt(m,True).replace("-","−"),ha="right",va="center",transform=ax.get_yaxis_transform(),
                    color=c,fontsize=10.5,weight="bold",family="DejaVu Sans")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(.04,.119,t("点为 12 个配对差的均值。线段为按类序重抽 20,000 次的 95% 百分位区间。视觉等权组将两个模型按相同类序共同抽取。",
              "Points show means over 12 paired orders. Intervals are 95% bootstrap percentiles. Vision resamples both models together."),color=hint,fontsize=10)
    fig.text(.04,.060,t("两任务开发集，三种方案采用相同的基础拟合样本和训练步数。v159d 在终点额外使用 150 张当前任务样本选向。",
              "Two development tasks with matched fit data and steps. v159d uses 150 extra current examples to select the final rotation."),color=hint,fontsize=10)
    fig.savefig(out/"paired.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    table()
    pairs()
