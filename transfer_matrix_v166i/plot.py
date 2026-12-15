"""Forest plot of the same 24 paired differences, generated from intervals.csv."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from math import ceil
from pathlib import Path

root = Path(__file__).resolve().parent/"results"
with (root/"intervals.csv").open() as f:
    data = {(r["arm"],r["metric"]):r for r in csv.DictReader(f) if r["ref"]=="fogo"}
series = [("adaptive","v166g","#007871"),("muon","Muon","#4759a3")]
panels = [("old","旧类准确率"),("new","新类准确率"),("avg","两组均分"),("af","遗忘减少量")]


def entry(arm,key):
    row = data[arm,key]
    m,l,h = (Decimal(row[k]) for k in ("mean","low","high"))
    return (-m,-h,-l,row["negative"]) if key=="af" else (m,l,h,row["positive"])


def label(d):
    value = d.quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return format(value,"+.2f").replace("-","−") if value else "0.00"


span = max(abs(float(x)) for a,_,_ in series for k,_ in panels for x in entry(a,k)[1:3])
step = max(1,ceil(span/3))
ink,muted,grid = "#14293a","#4b6171","#dde5ec"
items = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="590" viewBox="0 0 1180 590">',
         '<title>与 FOGO 的同组配对比较</title>',
         '<rect width="1180" height="590" fill="#fff"/>',
         '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']


def text(x,y,s,size=16,color=ink,anchor="start",weight=400):
    items.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def line(x1,y1,x2,y2,color=grid,w=1):
    items.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')


def axis(d):
    return 460+float(d)*83/step


text(30,43,"v166g 和 Muon 相对 FOGO 的差异",27,weight=700)
text(30,75,"CIFAR-100 开发集   /   ResNet-18   /   两个十类任务   /   24 组配对，方法间类序和训练种子相同",17,muted)
line(30,96,1150,96)
for x,desc in [(32,"指标"),(137,"方案")]:
    text(x,127,desc,16,muted)
text(335,127,"← FOGO 更好",16,muted,"middle")
text(585,127,"对比方案更好 →",16,muted,"middle")
text(892,127,"均值差  [95% 配对区间]",16,muted,"middle")
text(1101,127,"胜出组数",16,muted,"middle")
for i in range(-3,4):
    x = axis(step*i)
    line(x,143,x,481,muted if i==0 else grid,1.5 if i==0 else 1)
    text(x,506,str(i*step).replace("-","−"),15,muted,"middle")
for j,(key,desc) in enumerate(panels):
    y0 = 168+j*86
    if j:
        line(30,y0-27,1150,y0-27)
    text(32,y0+21,desc,16,ink,weight=600)
    for t,(arm,name,color) in enumerate(series):
        m,l,h,n = entry(arm,key)
        y = y0+31*t
        text(137,y+5,name,16,color,weight=600)
        line(axis(l),y,axis(h),y,color,3.6)
        for d in (l,h):
            line(axis(d),y-6,axis(d),y+6,color,1.8)
        items.append(f'<circle cx="{axis(m)}" cy="{y}" r="6.6" fill="{color}" stroke="white" stroke-width="1.2"/>')
        text(892,y+6,f"{label(m)}   [{label(l)}, {label(h)}]",17,color,"middle",600)
        text(1101,y+6,n+" / 24",17,ink,"middle")
line(30,523,1150,523)
text(31,550,"单位为百分点。遗忘减少量等于 FOGO 遗忘减去对应方法遗忘，所有指标均向右为优。",16,muted)
text(31,574,"每个点表示整对均值，区间按类序与种子整对重采样 20,000 次。胜出需严格更好，平局不计。",15,muted)
items.append("</g></svg>")
(root/"paired.svg").write_text("\n".join(items)+"\n")
