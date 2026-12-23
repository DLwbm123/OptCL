"""Chronological on-policy windows and separate triangular return matrices."""
import csv
from html import escape
import json
import math
from pathlib import Path
from xml.etree import ElementTree

out=Path(__file__).resolve().parent/"results"
load=lambda name:list(csv.DictReader((out/(name+".csv")).open()))
rows=load("curve")
evaluation=load("evaluation")
stages=load("stages")
totals=json.loads((out/"totals.json").read_text())
m=totals["completed"]
p=json.loads((out.parent/"plan.json").read_text())
steps=p["buffer"]
offset=[sum(p["lengths"][:j])*steps for j in range(m+1)]
names={"tuned":"调好 Adam","full":"整批历史"}
colors={"tuned":"#244d8b","full":"#007265"}
muted,ink,grid="#435d72","#142d42","#d6dfe6"
points={}
for r in stages:
    k=int(r["stage"])
    name=r["rule"]
    part=[z for z in rows if z["slot"]==r["slot"]]
    start=0
    values=[]
    reward=count=0.
    for z in part:
        done=int(z["episodes"])
        if done:
            reward+=float(z["ret"])*done
            count+=done
        step=int(z["step"])
        if step-start>=98*steps or step==p["lengths"][k-1]*steps:
            if count:values.append((offset[k-1]+.5*(start+step),reward/count))
            reward=count=0.
            start=step
    assert start==offset[k]-offset[k-1] and values
    points[name,k]=values
    if k==1:assert name in names

h=665+29*m
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="{h}" viewBox="0 0 1350 {h}" role="img" aria-labelledby="name explain">',
     '<title id="name">变摩擦策略的长程学习与回访</title>',
     '<desc id="explain">上方是在线训练曲线，底部两个三角表是各阶段结束后在已学地面的固定初值回报。深色表示较高回报。</desc>',
     '<rect width="1350" height="100%" fill="white"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']


def text(x,y,s,c=ink,size=16,bold=400,align="start"):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{align}">{escape(str(s))}</text>')


def line(x,y,u,v,c=grid,w=1,dotted=False):
    dash=' stroke-dasharray="5 5"' if dotted else ""
    svg.append(f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{c}" stroke-width="{w}"{dash}/>')


def num(x):
    return (str(round(x)) if abs(x)<1.e5 else f"{x:.1e}").replace("-","−")


text(36,47,"Ant 持续控制中的在线学习与旧地面回访",size=28,bold=700)
text(36,81,f"一颗训练种子   ·   每条路径 {offset[-1]:,} 环境步   ·   前三段为已有轨迹   ·   第四段起按原始状态继续训练",muted,17)
for j,name in enumerate(names):
    x=44+202*j
    line(x,119,x+36,119,colors[name],4)
    text(x+48,125,names[name],colors[name],18,600)
text(535,125,"横轴为百万环境步，每段上方标注摩擦系数。点为约 20 万步内的平均回合回报。",muted,16)
pos=lambda step:106+1199*step/offset[-1]
all_y=[y for k in points for x,y in points[k]]
idea=max(1.,(max(all_y)-min(0.,min(all_y)))/5.)
unit=10**math.floor(math.log10(idea))
tick=next(u*unit for u in (1,2,2.5,5,10) if u*unit>=idea)
bottom=min(0,math.floor(min(all_y)/tick))
top=math.ceil(max(all_y)/tick)
yy=lambda y:433-244*(y/tick-bottom)/(top-bottom)
svg.append(f'<rect x="106" y="177" width="{pos(offset[3])-106:.2f}" height="265" fill="#f3f5f7"/>')
for i in range(bottom,top+1):
    y=yy(i*tick)
    line(106,y,1305,y,muted if i==0 else grid)
    text(93,y+5,f"{i*tick:,.0f}".replace("-","−"),muted,15,400,"end")
for phase in range(1,m+1):
    left=pos(offset[phase-1])
    end=pos(offset[phase])
    text(.5*(left+end),165,f'{p["frictions"][phase-1]:.3f}',muted,15,600,"middle")
    if phase!=1:line(left,175,left,444,ink if phase==4 else "#99adb9",2 if phase==4 else 1.2,True)
    for name,c in colors.items():
        if phase==1 and name=="full":continue
        values=points[name,phase]
        xy=" ".join(f"{pos(x):.1f},{yy(y):.1f}" for x,y in values)
        svg.append(f'<polyline points="{xy}" stroke="{c}" stroke-width="2.4" stroke-linejoin="round" fill="none"/>')
        for x,y in values:svg.append(f'<circle cx="{pos(x):.1f}" cy="{yy(y):.1f}" r="2.7" fill="{c}"/>')
for o in offset:text(pos(o),466,str(round(o/1.e6)),muted,15,400,"middle")
text(36,511,"每阶段结束后，分别回访全部已见地面",size=21,bold=700)
text(36,539,"列表示评测的地面，行表示训练完成的阶段。对角线是各自首学，最下一行是最终回访。两表共用色阶。",muted,16)
baseline=next(r for r in evaluation if r["stage"]=="1")
alt=dict(baseline,rule="full")
table=evaluation+[alt]
numbers=[float(v["mean"]) for v in table]
low=min(0,min(numbers))
high=max(1.,max(numbers))
for j,name in enumerate(names):
    x0=42+j*658
    text(x0-7,576,names[name],colors[name],16,600)
    cell=536/m
    for k in range(1,m+1):
        text(x0+78+cell*(k-.5),576,str(k),muted,14,600,"middle")
        y=585+29*(k-1)
        text(x0+40,y+18,str(k),muted,14,500,"middle")
        for s in range(1,k+1):
            v=next(float(r["mean"]) for r in table if r["rule"]==name and int(r["stage"])==k and int(r["surface"])==s)
            t=(v-low)/(high-low)
            color="rgb("+",".join(str(round(a+(b-a)*t)) for a,b in zip((240,244,246),(9,75,91)))+")"
            x=x0+78+cell*(s-1)
            svg.append(f'<rect x="{x:.1f}" y="{y}" width="{cell-2:.1f}" height="27" rx="2" fill="{color}"/>')
            text(x+cell/2-1,y+18,num(v),"white" if t>.57 else ink,13.5,600 if k==s else 400,"middle")
text(36,h-30,"上方按在线随机动作统计。下方采用均值动作和每种地面的 16 个固定初值。两种评测口径分开解释。",muted,16)
svg.append("</g></svg>")
s="\n".join(svg)
ElementTree.fromstring(s)
(out/"horizon.svg").write_text(s+"\n")
