"""Draw episodic training returns by phase and report the held-out return separately."""
from pathlib import Path
from html import escape
from statistics import mean
from xml.etree import ElementTree
import math
import json
import csv

ink,muted,grid="#132d42","#485f70","#cfdae1"
names={"tuned":"调好 Adam","full":"双侧历史","free":"无历史惩罚","endpoint":"端点方向","within":"32 步交错"}
colors={"tuned":"#204d93","full":"#00736a","free":"#b65321","within":"#a73569","endpoint":"#7350ac"}
read=lambda p:json.loads(p.read_text())
sup=str.maketrans("0123456789","⁰¹²³⁴⁵⁶⁷⁸⁹")


def show(x):
    if abs(x)>=100000:
        e=math.floor(math.log10(abs(x)))
        return f"{x/10**e:.2f}×10".replace("-","−")+str(e).translate(sup)
    return f"{x:,.1f}".replace("-","−")


def make(root):
    root=Path(root)
    out=root/"results"
    p=read(root/"plan.json")
    schedule=read(out/"schedule.json")
    stats=read(out/"summary.json")
    stopped=stats["status"]=="failed_at_switch"
    n=stats["completed"]
    if stopped:
        schedule["lengths"]=schedule["lengths"][:n]
        schedule["order"]=[v for v in schedule["order"] if v[0]<n]
        p["rules"]=["tuned","full"]
    labels=dict(names)
    if p["version"]==349:
        labels.update(full="固定 A",free="A 去掉惩罚")
    else:
        labels.update(full="按批交错",free="只限制梯度内积")
    points=[]
    for i,(j,r,parent) in enumerate(schedule["order"]):
        data=read(out/f"run-{i}.json")
        ret=count=0.
        local=[]
        a=0
        for z in data["blocks"]:
            ret+=z["sums"][0]
            count+=z["sums"][5]
            if z["end"]-a>=98 or z["end"]==data["batches"]:
                if count:
                    x=(sum(schedule["lengths"][:j])+(z["end"]+a)/2)*p["buffer"]/1.e6
                    local.append((x,ret/count))
                a=z["end"]
                ret=count=0.
        points.append((r,j,local))
    w=1230
    h=625+len(p["rules"])*42
    heading="固定 A 在第一次换地面前已失稳" if stopped else "变摩擦 Ant 的训练回报和旧地面回访"
    summary=("本次只有第一段共同完成，独立评估用均值动作。跨阶段比较缺失。" if stopped else
             "按完整回合所在的采样窗口加权。竖虚线是摩擦变化。下方表格为各切换等权的切换后早期及末期回报、独立旧地面回报和下降。")
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="heading details">',
        f'<title id="heading">{heading}</title>',
        f'<desc id="details">{summary}</desc>',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    def text(x,y,s,c=ink,size=17,bold=400,align="start"):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{escape(str(s))}</text>')
    def path(x,y,x2,y2,c=grid,wide=1,dashed=False):
        typ=' stroke-dasharray="5 4"' if dashed else ''
        svg.append(f'<path d="M{x:.2f} {y:.2f} L{x2:.2f} {y2:.2f}" stroke="{c}" stroke-width="{wide}"{typ}/>')
    text(35,43,heading,size=28,bold=700)
    text(35,75,"单颗训练种子   ·   在线完整回合按结束步归组   ·   横轴为百万环境步"+("" if stopped else "   ·   段间竖线表示摩擦变化"),muted)
    for i,r in enumerate(p["rules"]):
        x=44+228*i
        path(x,111,x+34,111,colors[r],4)
        text(x+44,117,labels[r],colors[r],17,600)
    all_y=[y for _,_,pts in points for _,y in pts]
    symlog=max(map(abs,all_y))>1e6
    low=min(min(all_y),0)
    high=max(max(all_y),0)
    if symlog:
        trans=lambda y:math.copysign(math.log10(1+abs(y)),y)
        ticks=[0]+[a*10.**i for a in (-1,1) for i in range(3,40,3) if low<=a*10.**i<=high]
        lo=trans(low)-.8
        hi=trans(high)+.8
    else:
        trans=lambda y:y
        idea=(high-low)/5 if high>low else 1
        unit=10**math.floor(math.log10(idea))
        spacing=next(v*unit for v in (1,2,2.5,5,10) if v*unit>=idea)
        l,h2=math.floor(low/spacing),math.ceil(high/spacing)
        ticks=[k*spacing for k in range(l,h2+1)]
        lo,hi=(l-.15)*spacing,(h2+.15)*spacing
    xmax=sum(schedule["lengths"])*p["buffer"]/1e6
    pos=lambda x:116+x*1061/xmax
    vertical=lambda y:453-275*(trans(y)-lo)/(hi-lo)
    for tick in sorted(ticks):
        y=vertical(tick)
        path(116,y,1177,y,muted if tick==0 else grid,1.3 if tick==0 else 1)
        text(103,y+5,show(tick) if tick else '0',muted,15,400,"end")
    for tick in range(0,math.floor(xmax+.001)+1):
        text(pos(tick),478,str(tick),muted,16,400,'middle')
    for j in range(n):
        a=sum(schedule["lengths"][:j])*p["buffer"]/1e6
        b=sum(schedule["lengths"][:j+1])*p["buffer"]/1e6
        text(pos((a+b)/2),158,"摩擦 %.3f"%p["frictions"][j],muted,16,600,"middle")
        if j:path(pos(a),166,pos(a),455,muted,1.5,True)
    for r,j,pts in sorted(points,key=lambda v:int(v[0]=="full")):
        c=colors[r]
        loc=' '.join(f"{pos(x):.1f},{vertical(y):.1f}" for x,y in pts)
        svg.append(f'<polyline points="{loc}" fill="none" stroke="{c}" stroke-width="2.6" stroke-linejoin="round"/>')
        for x,y in pts:
            svg.append(f'<circle cx="{pos(x):.1f}" cy="{vertical(y):.1f}" r="3.4" fill="{c}"><title>{escape(labels[r])} {x:.2f}M  {show(y)}</title></circle>')
    legend=("纵轴使用带符号对数，保留发散读数。" if symlog else "纵轴为每个完整回合的平均回报。")
    first="两条 A 共享首段。" if p["version"]==349 else "所有分支共用首段 Adam，图中只画一次。"
    text(38,511,legend+first+("下表只计首段。独立评测使用 16 个初值和均值动作。" if stopped else "下表对切换次数等权，保持按均值动作独立评测。"),muted,16)
    svg.append('<rect x="32" y="533" width="1165" height="42" fill="#edf3f5" rx="5"/>')
    text(50,561,"配置",muted,17,600)
    cols=["前 20 万步回报","末 20 万步回报"]+(["首段独立评测","越出比率区间"] if stopped else ["已学旧地面回报","旧地面下降 ↓"])
    keys=["start","end"]+(["evaluation","clipped"] if stopped else ["seen_old","old_drop"])
    for x,s in zip([397,641,885,1121],cols):
        text(x,561,s,muted,16,600,"middle")
    for i,rule in enumerate(p["rules"]):
        y=604+42*i
        row=stats["performance"][rule]
        text(50,y,labels[rule],colors[rule],18,600)
        for x,k in zip([397,641,885,1121],keys):
            text(x,y,f'{row[k]:.2%}' if k=="clipped" else show(row[k]),ink,17,500,"middle")
        path(36,y+13,1194,y+13)
    text(36,h-15,"切换后价值网络出现非有限数，缺少任何完整的切换后配对。" if stopped else "旧地面下降为首学回报减去回访回报。负值表示改善。单颗种子仅供开发分析。",muted,15)
    svg.append("</g></svg>")
    s="\n".join(svg)
    ElementTree.fromstring(s)
    (out/"returns.svg").write_text(s+"\n")

if __name__=="__main__":
    make(Path(__file__).resolve().parent)
