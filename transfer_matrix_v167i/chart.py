"""Reproducible figures for the complete two-by-two design. Standard library."""
from decimal import Decimal, ROUND_HALF_UP
import csv
from html import escape
from math import ceil
from statistics import mean
from scoring import cfg,names,root

ink,muted,grid = "#153346","#47657B","#DCE5EB"
colors = ("#007569","#AD5216")
labels = ("v167i","FOGO")


def read(stem):
    with (root/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(a,delta=False):
    n = Decimal(str(a)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return format(n,"+.2f" if delta and n else ".2f").replace("-","−")


class Figure:
    def __init__(self,title,h):
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{h}" viewBox="0 0 1240 {h}">',
                      f'<title>{escape(title)}</title><rect width="1240" height="{h}" fill="white"/>',
                      '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
        self.text(36,47,title,28,bold=True)

    def text(self,x,y,s,size=17,color=ink,anchor="start",bold=False):
        weight = 700 if bold else 400
        self.lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')

    def line(self,x,y,a,b,c=grid,w=1):
        self.lines.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{w}"/>')

    def point(self,i,x,y,label):
        tip = f'<title>{escape(label)}</title>'
        if i==0:
            self.lines.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{colors[0]}" stroke="white" stroke-width="1.3">{tip}</circle>')
        else:
            self.lines.append(f'<path d="M {x} {y-6.5} l 6.5 6.5 -6.5 6.5 -6.5 -6.5 Z" fill="{colors[1]}" stroke="white" stroke-width="1">{tip}</path>')

    def write(self,name):
        (root/name).write_text("\n".join(self.lines+["</g></svg>"])+"\n")


def trajectory():
    rows = read("stages")
    summary = {(r["model"],r["arm"]):r for r in read("summary")}
    f = Figure("十任务类增量学习中的保持与可塑性",950)
    f.text(36,81,"CIFAR-100 官方测试    /    2 个类序 × 2 个种子    /    同一架构内配对比较",18,muted)
    for i,name in enumerate(labels):
        x = 924+137*i
        f.line(x-19,60,x+19,60,colors[i],3)
        f.point(i,x,60,name)
        f.text(x+28,66,name,18,colors[i],bold=True)
    f.line(36,105,1204,105)
    f.line(620,123,620,858)
    for m,model in enumerate(cfg["models"]):
        x = 39+m*602
        f.text(x,147,cfg["architectures"][model],23,bold=True)
        locations = [174,285,405,506]
        for u,desc in zip(locations,("最终准确率 ↑","平均遗忘 ↓","首学均值 ↑","末组 ↑")):
            f.text(x+u,191,desc,16,muted,"middle")
        for i,a in enumerate(names):
            y = 225+i*32
            f.text(x,y,labels[i],18,colors[i],bold=True)
            for u,k in zip(locations,("acc","af","plasticity","last")):
                f.text(x+u,y,fmt(summary[model,a][k]),18,colors[i],"middle",True)
        f.line(x,276,x+551,276)
        for r,(key,desc) in enumerate((("accuracy","各阶段全部已见类准确率（%）"),
                                        ("current","各阶段刚学完的新类准确率（%）"))):
            y = 335+288*r
            f.text(x,y-21,desc,18,bold=True)
            for t in range(0,101,20):
                b = y+191-1.91*t
                f.line(x+47,b,x+541,b)
                f.text(x+35,b+5,t,15,muted,"end")
            xs = [x+47+j*494/9 for j in range(10)]
            for j,c in enumerate(xs):
                f.text(c,y+216,f"T{j+1}",15,muted,"middle")
            for i,arm in enumerate(names):
                batch = [u for u in rows if u["model"]==model and u["arm"]==arm]
                points = []
                for j,c in enumerate(xs):
                    obs = [float(u[key]) for u in batch if int(u["stage"])==j+1]
                    assert len(obs)==4
                    z = mean(obs)
                    points.append((c,y+191-1.91*z,z))
                for (a,b,_),(u,v,_) in zip(points,points[1:]):
                    f.line(a,b,u,v,colors[i],3)
                for j,(a,b,z) in enumerate(points):
                    f.point(i,a,b,f"{labels[i]}  T{j+1}  {fmt(z)}%")
    f.line(36,868,1204,868)
    f.text(36,900,"每个点为该架构四个组合的均值，阶段末用全部已见类联合预测。首学均值取对角线上十次新类准确率的平均值。",17,muted)
    f.text(36,929,"平均遗忘单位为百分点，用旧九组各自最高准确率减最终准确率。两架构复用相同组合，结果分开解释。",17,muted)
    f.write("sequence.svg")


def paired():
    rows = read("effects")
    f = Figure("每个类序和种子上，优势是否一致？",816)
    f.text(36,81,"CIFAR-100 十任务    /    v167i 相对 FOGO    /    每格单位为百分点，正值均有利于 v167i",18,muted)
    f.line(36,104,1204,104)
    panels = [("acc","最终准确率提升",1),("af","平均遗忘减少",-1),
              ("plasticity","首学均值提升",1),("last","末组提升",1)]
    for j,(metric,name,sign) in enumerate(panels):
        x = 332+j*239
        f.text(x,146,name,18,ink,"middle",True)
        bound = max(1,ceil(max(abs(float(r[metric])) for r in rows)))
        for m,model in enumerate(cfg["models"]):
            y = 205+m*263
            batch = [r for r in rows if r["model"]==model]
            assert len(batch)==4
            if j==0:
                f.text(36,y-23,cfg["architectures"][model],19,bold=True)
                f.line(36,y+156,1204,y+156)
            a = x-35
            f.line(a,y-6,a,y+152,"#9AAEBB",1.4)
            for i,r in enumerate(batch):
                b = y+12+39*i
                if j==0:
                    f.text(36,b+6,r["order"]+"  /  "+r["seed"],16,muted)
                value = sign*Decimal(r[metric])
                u = a+float(value)*65/bound
                c = colors[int(value<0)] if value else muted
                f.line(a-65,b,a+65,b,grid)
                f.line(a,b,u,b,c,5)
                f.lines.append(f'<circle cx="{u}" cy="{b}" r="4.4" fill="{c}"/>')
                f.text(x+102,b+6,fmt(value,True),17,c,"end",True)
            if j==0:
                f.text(36,y+184,"四组均值",17,ink,bold=True)
            f.text(x+102,y+184,fmt(sign*mean(Decimal(r[metric]) for r in batch),True),18,ink,"end",True)
        f.text(x,696,f"±{bound} 点",15,muted,"middle")
    f.line(36,718,1204,718)
    f.text(36,752,"各列以零为中心，横线尺度按该列两种模型的最大绝对差值设置。绿色向右为改善，橙色向左为下降。",17,muted)
    f.text(36,783,"每种架构只有两个不同类序。四格表示同一组类序和种子的交叉组合，用于描述趋势，不作显著性检验。",17,muted)
    f.write("paired.svg")


def render():
    trajectory()
    paired()


if __name__=="__main__":
    render()
