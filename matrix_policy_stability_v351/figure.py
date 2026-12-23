"""Plot per-rollout policy drift alongside the total gradient norm observed before clipping."""
import csv
import math
from html import escape
from pathlib import Path
from xml.etree import ElementTree

dst=Path(__file__).resolve().parent/"results"
palette={"direct":("#8551a0","固定 A 无上限"),"guard":("#bb483b","固定 A 有上限"),
        "matrix":("#00756c","仅矩阵使用 A"),"vector":("#b37700","仅向量使用 A"),
        "reference":("#174c91","全用 Adam")}
with (dst/"batches.csv").open() as f:
    rows=list(csv.DictReader(f))
data={k:[r for r in rows if r["name"]==k] for k in palette}
n=max(map(len,data.values()))
assert n==98 and all(0<len(x)<=n for x in data.values())

ink="#132d42"
sub="#415e73"
grid="#d4dfe6"
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="758" viewBox="0 0 1240 758" role="img" aria-labelledby="h d">',
     '<title id="h">首次策略学习中的近似 KL 和裁剪前梯度范数</title>',
     '<desc id="d">同一起点五条轨迹，各点为一个采样批。下图虚线为原作者的更新前总梯度范数上限。</desc>',
     '<rect width="1240" height="758" fill="#fff"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']


def text(x,y,s,c=ink,m=17,w=400,a="start"):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{m}" fill="{c}" font-weight="{w}" text-anchor="{a}">{escape(s)}</text>')


def line(x0,y0,x1,y1,c=grid,width=1,dash=False):
    style=' stroke-dasharray="6 5"' if dash else ""
    svg.append(f'<path d="M{x0:.1f} {y0:.1f} L{x1:.1f} {y1:.1f}" stroke="{c}" stroke-width="{width}"{style}/>')


text(36,45,"第一次学习时，策略变动和梯度限幅谁先出现",m=27,w=700)
text(36,78,"Ant    ·    一颗种子    ·    每个采样批包含 2,048 次环境交互和 160 次参数更新    ·    纵轴为常用对数刻度",sub)
for i,(k,(c,label)) in enumerate(palette.items()):
    x=42+i*231
    line(x,115,x+34,115,c,3.2)
    text(x+44,121,label,c,17,600)
sup=str.maketrans("0123456789-","⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
pos=lambda t:100+1080*(t-1)/(n-1)
for j,(field,title) in enumerate([("kl","更新时的平均近似 KL"),("max_gradient","更新前总梯度范数峰值")]):
    y0=183+j*260
    y1=y0+195
    text(38,y0-15,title,m=19,w=600)
    assert all(float(r[field])>0 for r in rows)
    nums=[math.log10(float(r[field])) for r in rows]
    lo=math.floor(min(nums))
    hi=math.ceil(max(nums))
    if j:hi=max(10,hi)
    y=lambda value:y1-(y1-y0)*(value-lo)/(hi-lo)
    inc=max(1,math.ceil((hi-lo)/5))
    ticks=[t for t in range(lo,hi+1) if t%inc==0]
    for tick in ticks:
        line(100,y(tick),1180,y(tick))
        text(87,y(tick)+5,"10"+str(tick).translate(sup),sub,16,400,"end")
    for t in [1,14,28,42,56,70,84,98]:
        line(pos(t),y0,pos(t),y1)
        text(pos(t),y1+21,str(t),sub,15,400,"middle")
    for name,(c,label) in palette.items():
        pts=[(pos(int(r["window"])),y(math.log10(float(r[field])))) for r in data[name]]
        values=" ".join(f"{x:.1f},{v:.1f}" for x,v in pts)
        svg.append(f'<polyline points="{values}" stroke="{c}" fill="none" stroke-width="2.1" stroke-linejoin="round"/>')
        svg.append(f'<circle cx="100" cy="{pts[0][1]:.1f}" r="3.7" fill="{c}"/>')
    if j:
        line(100,y(9),1180,y(9),ink,1.5,True)
        text(1175,y0-15,"虚线为上游的 10⁹ 上限",sub,16,500,"end")
text(641,690,"采样批序号",sub,16,500,"middle")
text(38,726,"曲线仅画到各配置实际记录的最后一批。中断后没有补值。该图仅用于判断第一次学习的稳定性。",sub,16)
svg.append("</g></svg>")
s="\n".join(svg)
ElementTree.fromstring(s)
(dst/"diagnostic.svg").write_text(s+"\n")
