"""Reproducible paired-effect chart. Execute from a stage directory."""
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from math import ceil
from pathlib import Path
import csv
import json


def fmt(x):
    d = Decimal(str(x)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return format(d,"+.2f").replace("-","−") if d else "0.00"


def render():
    cfg = json.loads(Path("lock.json").read_text())
    out = Path("results")
    main,n = cfg["primary"],len(cfg["pairs"])
    with (out/"intervals.csv").open() as f:
        t = {(r["arm"],r["ref"],r["metric"]):r for r in csv.DictReader(f)}
    items = [("old","旧类准确率",1),("new","新类准确率",1),("avg","均分",1),("af","遗忘减少量",-1)]
    ink,muted,grid = "#162f42","#476073","#d9e3ea"
    colors = ("#586baf","#067367")
    label = cfg.get("figure_label","v167")
    dims = 'width="1150" height="655" viewBox="0 0 1150 655"'
    doc = [f'<svg xmlns="http://www.w3.org/2000/svg" {dims}>',
           '<title>同一批配对上，相对 FOGO 的变化</title>',
           '<rect width="1150" height="655" fill="white"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x,y,s,size=16,color=ink,anchor="start",bold=False):
        w = 700 if bold else 400
        doc.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def line(x,y,u,v,color=grid,w=1):
        doc.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{w}"/>')

    def row(arm,k,sign):
        d = t[arm,"fogo",k]
        center,lo,hi = (Decimal(d[x]) for x in ("mean","low","high"))
        return (center,lo,hi,d["positive"]) if sign==1 else (-center,-hi,-lo,d["negative"])

    methods = [("adaptive","v166g"),(main,label)]
    bound = max(abs(float(v)) for a,_ in methods for k,_,sign in items for v in row(a,k,sign)[1:3])
    step = max(1,ceil(bound/4))

    def axis(value):
        return 500+float(value)*65/step

    text(30,42,label+" 与 v166g 相对 FOGO 的表现",26,bold=True)
    text(30,74,f"CIFAR-100 两个十类任务   /   ResNet-18   /   {n} 组开发配对   /   正值均表示该方法更好",17,muted)
    line(30,92,1120,92)
    for x,desc in [(30,"指标"),(147,"方法")]:
        text(x,121,desc,16,muted)
    for x,desc in [(370,"← FOGO 更好"),(630,"候选更好 →"),(907,"均值差和 95% 配对区间"),(1080,"胜出")]:
        text(x,121,desc,16,muted,"middle")
    for i in range(-4,5):
        x = axis(i*step)
        line(x,136,x,502,muted if i==0 else grid,1.5 if i==0 else 1)
        text(x,524,str(i*step).replace("-","−"),15,muted,"middle")
    for j,(k,desc,sign) in enumerate(items):
        y = 165+j*92
        if j:
            line(30,y-29,1120,y-29)
        text(30,y+23,desc,16,bold=True)
        for l,(arm,name) in enumerate(methods):
            color = colors[l]
            m,lo,hi,count = row(arm,k,sign)
            b = y+35*l
            text(147,b+6,name,16,color,bold=True)
            line(axis(lo),b,axis(hi),b,color,3.5)
            for u in (lo,hi):
                line(axis(u),b-6,axis(u),b+6,color,1.6)
            doc.append(f'<circle cx="{axis(m)}" cy="{b}" r="6.5" fill="{color}" stroke="white" stroke-width="1"/>')
            text(907,b+6,f"{fmt(m)}  [{fmt(lo)}, {fmt(hi)}]",16,color,"middle",True)
            text(1080,b+6,f"{count}/{n}",16,ink,"middle")
    line(30,545,1120,545)
    text(30,576,"单位为百分点。末项为 FOGO 的遗忘减去各方法遗忘。胜出指在同一组上严格更好。",16,muted)
    text(30,604,"每个点取配对差的平均值，横线按类序和种子整对重采样 20,000 次。两行使用相同配对。",16,muted)
    text(30,632,"所有结果来自开发划分，最终统一在二十类中预测，无推断校准。",16,muted)
    doc.append("</g></svg>")
    (out/"comparison.svg").write_text("\n".join(doc)+"\n")


if __name__ == "__main__":
    render()
