"""Paired changes in return. Each row is a control in the same acquisition and seed."""
from pathlib import Path
from html import escape
import csv
import math
from xml.etree import ElementTree

dst=Path(__file__).resolve().parent/"results"
with (dst/"paired.csv").open() as f:
    pairs=list(csv.DictReader(f))
seeds=sorted({int(p["seed"]) for p in pairs})
n=len(seeds)
assert len(pairs)==3*n
rules={"tuned":"调好 Adam","free":"只作梯度投影","full":"原历史约束"}
cols=[("start","新地面早期"),("end","新地面末期"),("terminal_old","最终回访旧地面"),("terminal_new","最终评测新地面")]
vals=[float(p[k]) for p in pairs for k,_ in cols]
max_abs=max(1.,max(map(abs,vals)))
height=252+n*177
ink,muted="#142c42","#465c6f"
pos,neg="#006b62","#a04d28"
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{height}" viewBox="0 0 1320 {height}" role="img" aria-labelledby="name desc">',
     '<title id="name">保留步长和当前梯度内积后的回报差</title>',
     '<desc id="desc">新方向减对照。前两列是两次切换的平均训练回报差，后两列是终点独立评测差。每颗种子单列。</desc>',
     '<rect width="1320" height="100%" fill="white"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']


def text(x,y,s,color=ink,size=16,bold=400,anchor="start"):
    svg.append(f'<text x="{x:.1f}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{escape(s)}</text>')


def line(x,y,u,v,c="#d6e0e5",w=1):
    svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}"/>')


text(38,46,"保留步长和梯度内积后，改变方向的收益",size=29,bold=700)
text(38,80,"方向更新减同起点对照，单位为回合回报。各列共用比例尺，绿条向右表示回报提高，棕条向左表示回报降低。",muted,17)
svg.append('<rect x="32" y="102" width="1256" height="45" rx="5" fill="#eef3f6"/>')
text(50,131,"比较对象",muted,17,600)
centers=[297,568,839,1110]
for x,(_,title) in zip(centers,cols,strict=True):
    text(x+35,131,title,muted,17,600,"middle")
for j,seed in enumerate(seeds):
    sub=[p for p in pairs if int(p["seed"])==seed]
    top=158+j*177
    text(49,top+21,f"种子 {seed}    "+("开发，沿用相同首段" if seed==0 else "新初始化与摩擦序列"),ink,17,700)
    for x in centers:
        line(x,top+33,x,top+150,"#91a5b2",1.6)
    for i,(name,label) in enumerate(rules.items()):
        r=next(row for row in sub if row["against"]==name)
        y=top+50+i*41
        text(49,y+6,label)
        for x,(k,_) in zip(centers,cols,strict=True):
            a=float(r[k])
            offset=93*a/max_abs
            col=pos if a>=0 else neg
            svg.append(f'<rect x="{min(x,x+offset):.2f}" y="{y-6}" width="{abs(offset):.2f}" height="12" fill="{col}" rx="1"/>')
            text(x+164,y+6,f"{a:+.1f}".replace("-","−"),col,16,600,"end")
    line(38,top+158,1283,top+158)
text(38,height-54,"早期与末期分别为每次换地面后首尾 200,704 步，两次切换等权。最终回访旧地面为前两种摩擦的等权回报。",muted,16)
text(38,height-23,"每个独立评测使用 16 个固定初值和策略均值动作。不同种子的摩擦序列不同，不能把这些初值当成独立训练。",muted,16)
svg.append("</g></svg>")
image="\n".join(svg)+"\n"
ElementTree.fromstring(image)
(dst/"paired.svg").write_text(image)
