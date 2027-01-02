"""Generate a paired seed plot from one completed stage. No third-party dependencies."""
import csv
from html import escape
from math import ceil
from pathlib import Path
from statistics import mean
import sys
from xml.etree import ElementTree as ET


base=Path(__file__).resolve().parent.parent
titles={
 381:"Office-Home · 方向和参考对保留的影响",
 382:"PACS · 关闭 FOGO 域间操作",
 383:"PACS · 同训练器外部优化器对照",
 384:"Office-Home · 共享划分下的架构迁移",
 385:"Office-Home · 局部混排过渡与平稳训练",
 386:"CIFAR-10 · 从头训练与外部 DER++"}
labels={"continuous":"连续 Adam","sign":"随机符号","reset":"重设参考","fogo":"原生 FOGO",
        "online":"在线 FOGO","spin":"SPIN","muon":"Muon","stable":"STABLE","restart":"重建 Adam",
        "deit":"DeiT-Tiny","resnet":"ResNet-18","both":"两架构均值"}


def groups(v):
    if v==381:
        for a in ("continuous","sign","reset","fogo"):
            yield labels[a],a,{}
    if v in (382,383):
        for d in ("PACS",):
            for a in (("fogo","online") if v==382 else ("spin","stable","muon")):
                yield d+" · "+labels[a],a,dict(dataset=d)
    if v==384:
        for m in ("ResNet-18","DeiT-Tiny"):
            yield m+" · 连续 Adam","continuous",dict(model=m)
    if v==385:
        for stream in ("transition","mixed"):
            for m in ("resnet","deit"):
                yield ("过渡" if stream=="transition" else "平稳")+" · "+labels[m],"continuous",dict(model=m,stream=stream)
    if v==386:
        for a in ("continuous","restart","fogo"):
            yield labels[a],a,{}


def compute(v,records):
    metrics=("ap","old","nominal_learn" if v==385 else "learn","last")
    samples=[]
    for label,other,filters in groups(v):
        part=[r for r in records if all(r[k]==q for k,q in filters.items())]
        raw={(int(r["seed"]),r.get("order"),r["rule"]):r for r in part}
        assert len(raw)==len(part)
        seeds=sorted({k[0] for k in raw})
        assert len(seeds)=={381:5,382:2,383:2,384:2,385:8,386:5}[v]
        cells=[]
        for k in metrics:
            if filters.get("stream")=="mixed" and k!="ap":
                cells.append(None)
                continue
            values=[]
            for s in seeds:
                orders=[o for seed,o,a in raw if seed==s and a=="response"]
                expected=1 if v==386 or filters.get("stream")=="mixed" else 4 if v==385 else 3
                assert len(orders)==expected
                values.append(mean(float(raw[s,o,"response"][k])-float(raw[s,o,other][k]) for o in orders))
            cells.append(values)
        samples.append((label,cells))
    return samples


def render(v,samples):
    w=1330
    h=240+84*len(samples)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           'font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">',
           '<title>'+escape(titles[v])+'</title>',
           '<desc>ResponseAdam 减对照组的百分点差。每个圆点是一颗种子内配对差值的均值，菱形是所有种子的等权均值。</desc>']
    def rect(x,y,width,height,fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')
    def text(x,y,value,size=18,color="#163047",weight=400,anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}">{escape(str(value))}</text>')
    def line(x,y,r,t,color,size=1):
        parts.append(f'<line x1="{x}" y1="{y}" x2="{r}" y2="{t}" stroke="{color}" stroke-width="{size}"/>')
    rect(0,0,w,h,"white")
    text(30,40,titles[v],26,weight=700)
    comp="连续 Adam" if v in (384,385) else "各行对照"
    text(30,75,"ResponseAdam 减"+comp+"，单位为百分点。圆点为种子内均值，菱形和右侧数字为种子等权均值。",17,"#455C70")
    heads=["终点 AP","旧组终点","名义首学" if v==385 else "平均首学","末组终点"]
    text(30,124,"条件与对照" if v in (382,383,384,385) else "对照组",18,weight=700)
    scales=[]
    for k,t in enumerate(heads):
        x=318+251*k
        all_values=[abs(val) for _,cell in samples if cell[k] for val in cell[k]]
        limit=max(1,ceil(max(all_values)))
        scales.append(limit)
        text(x+76,111,t,18,weight=700,anchor="middle")
        for coord,sign in [(0,"−"+str(limit)),(76,"0"),(152,"+"+str(limit))]:
            text(x+coord,137,sign,14,"#557084",anchor="middle")
    for i,(label,cells) in enumerate(samples):
        y=151+84*i
        rect(20,y,w-40,84,"#F2F6F9" if i%2==0 else "#FAFBFD")
        text(30,y+49,label,18,weight=600)
        for k,values in enumerate(cells):
            x=318+251*k
            if not values:
                text(x+76,y+48,"不适用",16,"#6D7E8A",anchor="middle")
                continue
            n=len(values)
            def loc(q):
                return round(x+76+76*q/scales[k],2)
            line(x,y+42,x+152,y+42,"#CBD6DE")
            line(x+76,y+8,x+76,y+76,"#9CB1C1",1.5)
            avg=mean(values)
            color="#006F67" if avg>=0 else "#A84E23"
            for j,val in enumerate(values):
                cy=y+42+(j-(n-1)/2)*min(13,60/(n-1))
                fill="white" if v==381 and j<2 else "#6D8294"
                parts.append(f'<circle cx="{loc(val)}" cy="{cy:.1f}" r="3.7" fill="{fill}" stroke="#576F82"/>')
            px,py=loc(avg),y+42
            parts.append(f'<path d="M{px} {py-8}l8 8 -8 8 -8 -8z" fill="{color}" stroke="white" stroke-width="1.2"/>')
            text(x+226,y+48,f"{avg:+.2f}".replace("-","−"),18,color,700,"end")
    note={
       381:"每颗种子平均三序。空心点为种子 0、1，实心点为新种子 2、3、4。各列刻度不同。",
       382:"每颗种子平均三序。在线 FOGO 是项目消融，保留起始域配置和在线状态，关闭域间交接。各列刻度不同。",
       383:"每颗种子平均三序。STABLE 接收真实边界。所有比较均为统一全参数流程下的移植。各列刻度不同。",
       384:"每颗种子平均三序。同一架构内作差，两种架构复用图像划分。各列刻度不同。",
       385:"过渡流先在种子内平均四序。平稳流没有域切换，后三项不适用。各列刻度不同。",
       386:"每组各五颗配对种子。主分数取交接前的五任务终点 AP。各列刻度不同。"}[v]
    text(30,h-49,note,16,"#435D74")
    text(30,h-21,"正值表示 ResponseAdam 得分较高。各列均为准确率差，图中不显示置信区间。",15,"#5B7084")
    parts.append("</svg>")
    xml="\n".join(parts)+"\n"
    ET.fromstring(xml)
    return xml


def main(v):
    out=next(base.glob(f"matrix_*_v{v}"))/"results"
    with (out/"runs.csv").open() as f:
        data=list(csv.DictReader(f))
    (out/"paired.svg").write_text(render(v,compute(v,data)))


if __name__=="__main__":
    main(int(sys.argv[1]))
