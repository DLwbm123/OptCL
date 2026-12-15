"""Relative accuracy changes on the same 24 streams. No fitting or score selection."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from math import ceil
from pathlib import Path
from statistics import mean


def fmt(v):
    rounded = Decimal(v).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return format(rounded, "+.2f").replace("-", "−") if rounded else "0.00"


def render(rows, pairs, target):
    panels = (("adaptive", "v166g", "上一版矩阵优化器", "#53678B"),
              ("oblique", "v167b", "主候选", "#007568"),
              ("path", "v167e", "增加有符号位移", "#3663BE"),
              ("split", "v167f", "条件仿射扩展", "#A6571C"))
    groups = {}
    for key, *_ in panels:
        records = [r for r in rows if r["arm"]==key and r["ref"]=="fogo"]
        assert [(int(r["order"]), int(r["seed"])) for r in records] == pairs
        vals = [(Decimal(r["old"]), Decimal(r["new"]), Decimal(r["avg"]), Decimal(r["af"])) for r in records]
        assert all(x+y==2*avg for x,y,avg,af in vals)
        groups[key] = vals
    n = len(pairs)
    bound = max(abs(u) for vals in groups.values() for row in vals for u in row[:2])
    step = max(1, ceil((bound+1)/4))
    ink, gray, grid = "#112F43", "#465F72", "#D7E2E8"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="1130" viewBox="0 0 1240 1130">',
           '<title>同一批类序中新旧类别准确率相对 FOGO 的变化</title>',
           '<desc>横坐标为旧类差，纵坐标为新类差。每组一个点，菱形是平均值。右上象限表示两组准确率都提升。</desc>',
           '<rect width="1240" height="1130" fill="white"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    add = svg.append

    def text(x,y,value,size=17,color=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    def line(x,y,a,b,color=grid,width=1,dash=""):
        stroke = f' stroke-dasharray="{dash}"' if dash else ''
        add(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}"{stroke}/>')

    text(36,46,"新旧类别能否同时提高？",31,bold=True)
    text(36,82,f"对 FOGO 的准确率差，单位为百分点    /    CIFAR-100 两个十类任务    /    {n} 组相同配对    /    ResNet-18",19,gray)
    line(36,106,1203,106)
    for index,(arm,name,desc,color) in enumerate(panels):
        vals = groups[arm]
        x,y = 36+index%2*603, 147+index//2*450
        cx,cy = x+205, y+203
        scale = 40/step
        text(x,y,name,25,color,True)
        text(x+110,y,desc,18,gray)
        add(f'<rect x="{cx}" y="{cy-160}" width="160" height="160" fill="#E2F5ED"/>')
        for i in range(-4,5):
            k = i*40
            col,w = (gray,1.5) if i==0 else (grid,1)
            line(cx+k,cy-160,cx+k,cy+160,col,w)
            line(cx-160,cy+k,cx+160,cy+k,col,w)
            if i%2==0:
                v = str(step*i).replace("-","−")
                text(cx+k,cy+182,v,15,gray,anchor="middle")
                text(cx-171,cy-k+5,v,15,gray,anchor="end")
        line(cx-160,cy-160,cx+160,cy+160,"#748BA0",1.5,"6 6")
        text(cx,cy+207,"旧类差",16,gray,anchor="middle")
        text(cx-160,cy-171,"新类差",16,gray)
        for (a,b,avg,af),(order,seed) in zip(vals,pairs):
            title = f"类序 {order}，种子 {seed}，旧类 {fmt(a)}，新类 {fmt(b)}，均分 {fmt(avg)}"
            add(f'<circle cx="{cx+float(a)*scale:.2f}" cy="{cy-float(b)*scale:.2f}" r="5.6" fill="{color}" fill-opacity=".66" stroke="white" stroke-width="1"><title>{title}</title></circle>')
        means = tuple(mean(column) for column in zip(*vals))
        u,v = cx+float(means[0])*scale,cy-float(means[1])*scale
        add(f'<path d="M {u:.2f} {v-10:.2f} l 10 10 -10 10 -10 -10 Z" fill="{ink}" stroke="white" stroke-width="2"/>')
        a = x+391
        for i,(label,value) in enumerate(zip(("旧类差","新类差","均分差","遗忘减少"),(*means[:3],-means[3]))):
            h = cy-123+34*i
            text(a,h,label,16,gray)
            text(a+163,h,fmt(value),18,color,True,"end")
        line(a,cy-1,a+163,cy-1)
        wins = (sum(u>0 and v>0 for u,v,_,_ in vals),sum(w>0 for _,_,w,_ in vals),sum(t<0 for _,_,_,t in vals))
        for i,(label,count) in enumerate(zip(("新旧同升","均分胜出","遗忘更少"),wins)):
            h = cy+33+37*i
            text(a,h,label,16,gray)
            text(a+163,h,f"{count} / {n}",17,ink,True,"end")
        if index==1:
            line(36,575,1203,575)
    line(36,1025,1203,1025)
    text(36,1061,"每个圆点代表一个类序与训练种子，菱形表示均值。右上浅绿区域为新旧同升，斜虚线上方为均分提高。",18,gray)
    text(36,1096,"遗忘减少量为 FOGO 遗忘减候选遗忘。每种方法从自己的首任务分数计算遗忘。所有胜出计数均采用严格不等式。",17,gray)
    add("</g></svg>")
    target.write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    cfg = json.loads(Path("lock.json").read_text())
    root = Path("results")
    assert cfg["fresh_pairs"] and cfg["verify"] == ["oblique","path","split"]
    with (root/"effects.csv").open() as f:
        render(list(csv.DictReader(f)),list(map(tuple,cfg["pairs"])),root/"pairs.svg")
