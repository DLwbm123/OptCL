"""Show the old/new trade-off for each paired stream, with common scales."""
import csv
import math
from html import escape
from pathlib import Path

out = Path(__file__).resolve().parent/"results"
with (out/"effects.csv").open() as f:
    data = [r for r in csv.DictReader(f) if r["arm"] == "adaptive"]
refs = [("fogo","FOGO"),("muon","Muon"),("adam","Adam")]
assert len(data) == 72
limit = max(abs(float(r[k])) for r in data for k in ("new","old"))
step = max(1, math.ceil((limit+.5)/4))
half = step*4
s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="554" viewBox="0 0 1200 554">',
     '<title>v166g 的旧类与新类得分在每一对上如何变化</title>',
     '<rect width="1200" height="554" fill="white"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
ink, muted, main = "#132c40", "#476072", "#006e65"


def text(x,y,label,size=16,color=ink,weight=400,anchor="middle"):
    s.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')


def line(x,y,u,v,color="#dfe8eb",w=1):
    s.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{w}"/>')


def label(x):
    return str(x).replace("-","−")


text(28,37,"v166g 在每组配对上保住了旧类还是新类？",26,ink,700,"start")
text(29,67,"横轴为旧类差，纵轴为新类差。每个点代表一对，橙色菱形代表均值。绿色区域内两项均提高。",17,muted,400,"start")
line(28,85,1172,85)
for i,(key,title) in enumerate(refs):
    rows = [r for r in data if r["ref"] == key]
    assert len(rows) == 24
    cx,cy,radius = 213+390*i,299,146
    color = main if i == 0 else "#41569b"
    vals = [(float(r["old"]),float(r["new"])) for r in rows]
    text(cx,116,("主对照   " if i == 0 else "辅助对照   ")+title,20,color,700)
    s.append(f'<rect x="{cx}" y="{cy-radius}" width="{radius}" height="{radius}" fill="#e2f5e9"/>')
    for n in range(-4,5,2):
        x,y = cx+radius*n/4, cy-radius*n/4
        c,w = ("#718ca0",1.5) if n==0 else ("#d4e0e6",1)
        line(x,cy-radius,x,cy+radius,c,w)
        line(cx-radius,y,cx+radius,y,c,w)
        text(x,cy+radius+20,label(n*step),14,muted)
        text(cx-radius-10,y+5,label(n*step),14,muted,400,"end")
    for row,(old,new) in zip(rows,vals):
        x,y = cx+radius*old/half, cy-radius*new/half
        desc = f'{row["order"]}   old {old:+.1f}   new {new:+.1f}'
        s.append(f'<circle cx="{x}" cy="{y}" r="5.1" fill="{color}" fill-opacity=".73" stroke="white" stroke-width=".9"><title>{desc}</title></circle>')
    a,b = (sum(v)/len(v) for v in zip(*vals))
    x,y = cx+radius*a/half,cy-radius*b/half
    s.append(f'<path d="M {x} {y-9} l 9 9 -9 9 -9 -9 Z" stroke="white" stroke-width="1.7" fill="#c24f06"/>')
    both = sum(u>0 and v>0 for u,v in vals)
    text(cx,498,f"旧类与新类同时提高   {both} / 24",17,color,600)
text(600,535,"单位为百分点，均以 v166g 减去对应参照。三个面板使用相同的 24 组类序和种子。",16,muted)
s.append("</g></svg>")
(out/"tradeoff.svg").write_text("\n".join(s)+"\n")
