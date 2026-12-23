"""Display where the two successive changes to Adam matter, with a common zero scale."""
import csv
import math
from html import escape
from pathlib import Path
from xml.etree import ElementTree

out=Path(__file__).resolve().parent/"results"


def rows(file):
    with (out/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


changes=rows("transitions")
delta=rows("differences")
stages=rows("stages")
avg=[r for r in rows("summary") if r["scope"]=="new"]
pairs=[("free","tuned"),("full","free"),("full","tuned")]
names={"tuned":"调好 Adam","free":"只作投影","full":"投影与整批历史"}
columns=["只作投影 − Adam","整批历史 − 只作投影","整批历史 − Adam"]
labels=["加入一阶非上升约束","再加入历史项","两项合计"]
values={}
for k in range(4,12):
    data=[r for r in changes if int(r["stage"])==k] if k<=10 else [r for r in delta if r["scope"]=="new"]
    for j,(a,b) in enumerate(pairs):
        values[k,j]=next(float(r["mean"]) for r in data if r["rule"]==a and r["against"]==b)
top=max(abs(v) for v in values.values())
scale=max(100,math.ceil(top/100)*100)
ink,muted,grid="#172f45","#456074","#d7e2e8"
positive,negative="#087668","#b44524"
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="920" viewBox="0 0 1250 920" role="img" aria-labelledby="head desc">',
     '<title id="head">Ant 七段在线学习对照及十个地面终点回访</title>',
     '<desc id="desc">以调好 Adam 为起点，先加入矩阵梯度投影，再加入历史方向。正值向右，负值向左。底表列出各方法实际回报。</desc>',
     '<rect width="1250" height="920" fill="white"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']


def text(x,y,s,c=ink,size=17,bold=400,side="start"):
    svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{side}">{escape(str(s))}</text>')


def rect(x,y,w,h,c,r=0):
    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{c}"/>')


def num(x,signed=False):
    val=float(x)
    return (f"{val:+,.0f}" if signed and abs(val)>=.5 else f"{val:,.0f}").replace("-","−")


text(33,45,"在梯度投影的基础上，历史约束改变了多少回报",size=28,bold=700)
text(35,79,"同一条变摩擦 Ant 训练流   ·   每条路径约 2,000 万环境步   ·   只比较三组各自继续训练的第 4 至 10 段",muted,17)
rect(31,101,1188,73,"#eff4f6",5)
text(48,143,"阶段",muted,17,600)
text(112,143,"摩擦",muted,17,600)
for j in range(3):
    center=346+j*339
    text(center,129,columns[j],ink,19,600,"middle")
    text(center,155,labels[j],muted,15,400,"middle")
for k in range(4,12):
    y=203+44*(k-4)
    if k==11:
        rect(31,y-21,1188,43,"#e9f3f1",5)
        text(46,y+6,"七段均值",ink,18,700)
    else:
        text(64,y+6,k,muted,17,600,"middle")
        mu=next(float(r["mu"]) for r in stages if int(r["stage"])==k)
        text(131,y+6,f"{mu:.3f}",ink,16,500,"middle")
        rect(32,y+21,1186,.8,grid)
    for j in range(3):
        center=314+j*339
        x=values[k,j]
        width=113*abs(x)/scale
        col=positive if x>=0 else negative
        rect(center-113,y-1,226,2,grid)
        rect(center if x>=0 else center-width,y-7,width,14,col,2)
        rect(center-.75,y-13,1.5,26,muted)
        text(center+189,y+6,num(x,True),col,17,700 if k==11 else 500,"end")
text(35,567,f"差值为每段完整在线回合回报的均值差，三列使用同一尺度（±{scale:,}）。向右为提高，向左为降低。各值独立取整。",muted,16)
text(33,619,"在线学习和最终回访分开看",size=23,bold=700)
rect(31,641,1188,48,"#eff4f6",4)
text(48,671,"矩阵更新",muted,16,600)
fields=["mean","start","end","old_final","current","terminal"]
for j,title in enumerate(["整段在线","切换早期","切换末期","终点旧地面","终点新地面","终点全部"]):
    text(297+164*j,671,title,muted,17,600,"middle")
for j,row in enumerate(avg):
    y=719+43*j
    text(48,y,names[row["rule"]],ink,17,550)
    for i,f in enumerate(fields):
        best=float(row[f])==max(float(a[f]) for a in avg)
        text(297+164*i,y,num(row[f]),positive if best else ink,18,700 if best else 400,"middle")
    rect(33,y+13,1183,1,grid)
text(35,855,"在线指标取七段等权均值，早期和末期各约 20 万步。终点评测用均值动作回访十个地面，每种摩擦 16 个固定初值。",muted,16)
text(35,887,"第 4、5 段的历史与 Adam 结果已在补充对照前看到。单颗训练种子，各段彼此相关。",muted,16)
svg.append("</g></svg>")
s="\n".join(svg)
ElementTree.fromstring(s)
(out/"separation.svg").write_text(s+"\n")
