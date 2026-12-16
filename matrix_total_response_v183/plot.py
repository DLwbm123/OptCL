"""Compact comparison of acquisition and retention at matched observation times."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"
previous = here.parent/"matrix_exposure_v182"/"results"
first = here.parent/"hundred_development_v181"/"results"


def load(folder, prefix, tag, label, color):
    def rows(suffix):
        with (folder/(prefix+"-"+suffix+".csv")).open() as src:
            return [v for v in csv.DictReader(src) if v["role"] == tag]
    summary = rows("summary")[0]
    data = rows("cells")
    assert int(summary["n"]) == 2 and len(data) == 110
    def point(stage):
        z = [float(r["accuracy"]) for r in data if int(r["stage"]) == stage and int(r["task"]) <= 5]
        assert len(z) == 10
        return mean(z)
    return dict(label=label, color=color, y=[point(k) for k in range(5,11)],
                **{key:float(summary[key]) for key in ("ap","af","old","learn","last")})


def draw():
    ink, muted, light = "#173750", "#46657b", "#dfe9ee"
    records = [load(first,"task","FOGO","FOGO",ink),
               load(first,"task","rms","统一步幅","#8997a8"),
               load(previous,"matched","matched","步幅缩小十倍","#8997a8"),
               load(previous,"response","response","逐任务响应","#447abd"),
               load(out,"length","length","只保留长度","#b55532"),
               load(out,"tight","tight","提前均分","#8760a9"),
               load(out,"pooled","pooled","共享总量","#087867")]
    def fmt(v):
        return str(Decimal(str(v)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
    def text(x,y,s,size=21,color=ink,weight=500,anchor="start"):
        content.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}"'
                       f' font-weight="{weight}" fill="{color}">{escape(str(s))}</text>')
    def rect(x,y,w,h,c):
        content.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def line(x1,y1,x2,y2,c,w=2):
        content.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{c}" stroke-width="{w}"/>')
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="875" viewBox="0 0 1420 875">',
               '<title>百类无回放新旧任务表现及前五组保持</title>',
               '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    rect(0,0,1420,875,"white")
    text(42,51,"CIFAR-100  任务增量   ·   逐任务约束和总量约束",34,ink,700)
    text(42,89,"训练集留出    /    AlexNet，无回放    /    两颗种子，两种类序，各十组    /    评估时给出任务编号",21,muted)
    rect(36,117,1348,47,"#e9f2f6")
    text(56,148,"矩阵更新规则",22,ink,700)
    for x,col in zip([410,621,836,1060,1285],["最终 AP ↑","遗忘 AF ↓","旧九组 ↑","首学 ↑","末组 ↑"]):
        text(x,148,col,22,ink,700,"middle")
    for i,r in enumerate(records):
        y = 197+46*i
        if i in (0,3,5,6):
            rect(36,y-30,7,32,r["color"])
        text(56,y,r["label"],22,r["color"] if i not in (1,2) else muted,650)
        for x,key in zip([410,621,836,1060,1285],["ap","af","old","learn","last"]):
            text(x,y,fmt(r[key]),23,ink,680 if key=="ap" else 500,"middle")
        line(36,y+13,1384,y+13,light,1)
    text(42,532,"固定追踪前五组    ·    在剩下五次任务切换后还保留多少",25,ink,700)
    text(42,566,"每条短线按相同的纵轴绘制，左右端点分别表示学完第 5 组和第 10 组时的平均准确率。",19,muted)
    tracks = [records[i] for i in (0,3,5,6)]
    hi = 5*(int(max(max(r["y"]) for r in tracks))//5+1)
    lo = 5*(int(min(min(r["y"]) for r in tracks))//5-1)
    ordinate = lambda v:642+(hi-v)/(hi-lo)*119
    for i,r in enumerate(tracks):
        x = 42+i*341
        text(x,609,r["label"],21,r["color"],650)
        for a in (hi,(lo+hi)/2,lo):
            line(x,ordinate(a),x+300,ordinate(a),light,1)
        pts = [(x+32+j*46,ordinate(v)) for j,v in enumerate(r["y"])]
        for a,b in zip(pts,pts[1:]):
            line(*a,*b,r["color"],3)
        for u,v in pts:
            content.append(f'<circle cx="{u}" cy="{v}" r="4" fill="{r["color"]}"/>')
        for j in (0,5):
            u,v = pts[j]
            text(u,v-13,fmt(r["y"][j]),19,r["color"],650,"middle")
            text(u,791,"第 5 组" if j==0 else "第 10 组",17,muted,500,"middle")
    line(36,812,1384,812,light)
    text(42,848,"准确率为 %，遗忘为百分点。各项均为两个配对的平均值。只保留长度的对照按自身每一步的参数点重新计算幅度。",19,muted)
    content.extend(["</g>","</svg>"])
    (out/"comparison.svg").write_text("\n".join(content)+"\n")


if __name__ == "__main__":
    draw()
