"""Show paired absolute returns with the same axis and separate selection from replication."""
from pathlib import Path
from html import escape
import math
import csv
from xml.etree import ElementTree

out=Path(__file__).resolve().parent/"results"
rows=list(csv.DictReader((out/"seeds.csv").open()))
assert len(rows)==12
names={"tuned":"调好 Adam","free":"只作梯度投影","full":"按整批交错",
       "within":"按 32 步交错","endpoint":"仅端点","turn":"保步长转向"}
palette={"tuned":"#3e5675","free":"#8197ac","full":"#017572","within":"#9d3762",
         "endpoint":"#8062a2","turn":"#bb5722"}
fields=["start","end","old","new","terminal"]
titles=["切换早期","切换末期","最终旧地面","最终新地面","最终三地面"]
limits=[float(z[k]) for k in fields for z in rows]
lo=min(0,math.floor(min(limits)/1000)*1000)
hi=max(1000,math.ceil(max(limits)/1000)*1000)
ink,muted="#132e43","#465c70"
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="892" viewBox="0 0 1350 892" role="img" aria-labelledby="h d">',
     '<title id="h">变摩擦 Ant 的切换速度和最终回报</title>',
     '<desc id="d">按训练种子和摩擦序列分开，前两列按两次切换等权，后三列是在所有训练结束后的固定初值评测。</desc>',
     '<rect width="1350" height="892" fill="white"/>',
     '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']


def text(x,y,s,c=ink,size=17,bold=400,side="start"):
    svg.append(f'<text x="{x:.1f}" y="{y}" fill="{c}" font-size="{size}" font-weight="{bold}" text-anchor="{side}">{escape(s)}</text>')


def line(x,y,u,v,c="#d5dfe6",w=1):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')


text(35,45,"变摩擦 Ant 的切换速度与终点保持",size=29,bold=700)
text(36,80,"每条路径约 600 万环境步。同一种子各组共用完全相同的首学终点。回合回报越高越好。",muted,18)
svg.append('<rect x="31" y="103" width="1288" height="47" rx="5" fill="#edf3f5"/>')
text(49,133,"矩阵更新",muted,17,600)
for j,k in enumerate(titles):
    text(292+j*226,133,k,muted,17,600,"middle")
for seed in (0,1):
    y=181+seed*316
    sub={r["rule"]:r for r in rows if int(r["seed"])==seed}
    title="种子 0    开发序列     0.296 → 0.240 → 0.039" if seed==0 else "种子 1    复核序列     0.120 → 0.452 → 0.082"
    text(47,y+1,title,size=19,bold=700)
    for i,(rule,name) in enumerate(names.items()):
        yy=y+40+43*i
        text(47,yy+6,name,ink,17,550)
        line(38,yy+21,1315,yy+21)
        for c,k in enumerate(fields):
            x=191+c*226
            v=float(sub[rule][k])
            left=x+143*(min(v,0.)-lo)/(hi-lo)
            length=abs(v)*143/(hi-lo)
            svg.append(f'<rect x="{x}" y="{yy-6}" width="143" height="12" rx="2" fill="#edf2f5"/>')
            svg.append(f'<rect x="{left:.2f}" y="{yy-6}" width="{length:.2f}" height="12" rx="2" fill="{palette[rule]}"/>')
            if lo<0:
                ax=x-143*lo/(hi-lo)
                line(ax,yy-9,ax,yy+9,"#526779")
            best=v==max(float(r[k]) for r in sub.values())
            text(x+205,yy+6,f"{v:,.0f}".replace("-","−"),ink if not best else "#005e59",16,700 if best else 400,"end")
text(38,820,"切换早期与末期各取约 20 万步，两次切换等权。最终评测每种地面用 16 个固定初值和均值动作。",muted,17)
text(38,853,"每列每个序列的最高回报加粗。两个序列同时改变了初始化和摩擦系数，不能据两条训练流判断显著性。",muted,17)
svg.append("</g></svg>")
s="\n".join(svg)
ElementTree.fromstring(s)
(out/"comparison.svg").write_text(s+"\n")
