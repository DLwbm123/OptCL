from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fonts

here=Path(__file__).resolve().parent
out=here/"results"


def table(path):
    with path.open() as f:
        return {(r["group"],r["arm"]):r for r in csv.DictReader(f)}


def render():
    families={f.name for f in fonts.fontManager.ttflist}
    font=next((s for s in ["Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC"]
               if s in families),None)
    if font:
        plt.rcParams["font.family"]=[font,"DejaVu Sans"]
    def t(zh,en):
        return zh if font else en
    ink="#153852"
    fig,axes=plt.subplots(1,3,figsize=(13.6,6.8),sharey=True)
    fig.subplots_adjust(left=.235,right=.97,bottom=.177,top=.74,wspace=.11)
    old=table(here.parent/"transfer_exchange_v158/results/summary.csv")
    cur=table(out/"summary.csv")
    groups=["cnn","transformer","language","all"]
    labels=["ResNet-18","DeiT-Tiny","Qwen LoRA",t("全部模型","All models")]
    methods=[t("主实验","Original"),t("补验复跑","Replication"),t("加纠错约束","Recovery")]
    rows=[]
    for j,group in enumerate(groups):
        for k,(data,arm) in enumerate(((old,"exchange"),(cur,"exchange"),(cur,"repair"))):
            flow=data[group,arm]
            pool=data[group,"pool"]
            won,lost,net=[float(flow[z])-float(pool[z]) for z in ("new_cross_won","new_cross_lost","new_cross")]
            assert abs(won-lost-net)<1.e-7
            rows.append((j,k,4*j+k,won,-lost,net))
    scale=max(.1,max(abs(v) for r in rows for v in r[3:]))
    cols=["#98aeba","#466a85","#008270"]
    heads=[t("多纠正","Extra corrections"),t("少翻错","Prevented reversals"),t("净变化","Net change")]
    for q,ax in enumerate(axes):
        ax.set_xlim(-1.46*scale,1.46*scale)
        ax.set_ylim(15.,-1.)
        ax.axvline(0,color="#a2b3c1",lw=.9)
        ax.set_title(heads[q],color=ink,size=13,weight="bold",pad=13)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        for j in (2.96,6.96,10.96):
            ax.axhline(j,color="#d7e0e6",lw=.8)
        for r in rows:
            j,k,y=r[:3]
            v=r[q+3]
            ax.barh(y,v,height=.62,color=cols[k])
            ax.text(v+(.045 if v>=-.00001 else -.045)*scale,y,
                    f"{v:+.2f}" if abs(v)>=.005 else "0.00",size=10,
                    color=ink,va="center",ha="left" if v>=-.00001 else "right")
            if q==0:
                ax.text(-.02,y,methods[k],ha="right",va="center",size=10,color=cols[k] if k else "#61819a",
                        transform=ax.get_yaxis_transform())
                if k==1:
                    ax.text(-.76,y,labels[j],ha="left",va="center",color=ink,size=11,weight="bold",
                            transform=ax.get_yaxis_transform())
    fig.text(.043,.902,t("跨组正确率由纠错和翻错共同决定","Both recoveries and reversals determine cross-group accuracy"),
             size=19,color=ink,weight="bold")
    fig.text(.043,.839,t("新开发集 D   /   每行均减去同一流的直接平均方案 P   /   单位为百分点",
             "New development set D   /   Differences from the paired pooled action P in percentage points"),
             size=11,color="#465f73")
    fig.text(.043,.096,t("从左到右，前两项相加得到净变化。正数均为有利。主实验和补验各 18 条新流，补验复跑和加纠错约束共享终点。",
        "The first two columns add to the third. Positive is beneficial. Original and replication have 18 streams each. Recovery shares replication endpoints."),
        fontsize=10,color="#435e73")
    fig.text(.043,.052,t("三组条形使用相同比例。跨组正确率只要求正确答案胜过组外输出，完整正确还要求组内胜出。",
        "All panels share a scale. Full accuracy additionally requires within-group success."),
        fontsize=10,color="#435e73")
    fig.savefig(out/"recovery.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    render()
