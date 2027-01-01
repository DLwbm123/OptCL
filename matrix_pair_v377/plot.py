"""Paper-facing paired outcomes. Dots are seeds, never individual domain orders."""
import csv,math
from html import escape
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

out=Path(__file__).resolve().parent/"results"


def rows(name):
    with (out/(name+".csv")).open()as f:
        return list(csv.DictReader(f))


def make():
    ref=rows("paired")
    ct=rows("contrasts")
    outlines=[("AP","all","ap"),("旧域","all","old"),("末域","all","last"),
              ("首学","all","learn"),("最差旧域","all","worst_old"),("混合 AP","mixed","ap")]
    panels=[]
    xvals=[-1.,1.]
    for model,title in (("transformer","DeiT-Tiny"),("cnn","ResNet-18")):
        result=[]
        for label,g,k in outlines:
            def keep(q):
                return q["model"]==model and q["control"]=="fogo"and q["group"]==g
            a=[float(q[k])for q in ref if keep(q)]
            c=next(q for q in ct if keep(q)and q["metric"]==k)
            center,lo,hi=(float(c[x])for x in ("delta","lower","upper"))
            assert len(a)==8 and abs(mean(a)-center)<1e-8
            result.append((label,a,center,lo,hi))
            xvals.extend(a+[lo,hi])
        panels.append((title,result))
    lo=math.floor(min(xvals))
    hi=math.ceil(max(xvals))
    left,right=195,852
    def scale(x):
        return left+(x-lo)/(hi-lo)*(right-left)
    ink="#163347"
    gray="#4C6375"
    def color(v):
        return "#067B6B" if v>=0 else "#B34524"
    def fmt(v):
        return f"{v:+.2f}".replace("-","−")
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="922" viewBox="0 0 1200 922" font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">']
    def line(x,y,x2,y2,c,w=1.):
        buf.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')
    def rect(x,y,w,h,c,r=0):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def text(x,y,t,pt=16,c=ink,align="start",weight=400):
        buf.append(f'<text x="{x}" y="{y}" font-size="{pt}" fill="{c}" text-anchor="{align}" font-weight="{weight}">{escape(t)}</text>')
    rect(0,0,1200,922,"white")
    text(33,46,"ResponseAdam 相对 FOGO 的准确率差",30,ink,weight=650)
    text(33,82,"PACS 开发留出集  /  8 颗配对种子  /  四种顺序等权  /  单位为百分点",18,gray)
    for j,(title,obs) in enumerate(panels):
        top=112+j*351
        rect(29,top,1142,38,"#EAF1F6",6)
        text(44,top+25,title,18,ink,weight=650)
        text(964,top+25,"均值",16,gray,"end")
        text(1074,top+25,"95% 配对区间",16,gray,"middle")
        stride=max(1,math.ceil((hi-lo)/10))
        for tick in range(lo,hi+1):
            if tick%stride and tick!=0:
                continue
            x=scale(tick)
            line(x,top+45,x,top+302,"#92A6B6" if tick==0 else "#E5EBF0",1.8 if tick==0 else 1)
            text(x,top+323,str(tick).replace("-","−"),14,gray,"middle")
        for i,(label,a,center,lower,upper) in enumerate(obs):
            y=top+66+i*43
            text(44,y+6,label,17,ink,weight=600 if i==0 else 400)
            for k,x in enumerate(a):
                dy=(-12,-8,-5,-2,2,5,8,12)[k]
                buf.append(f'<circle cx="{scale(x)}" cy="{y+dy}" r="3.5" fill="#71889B" opacity=".64"/>')
            c=color(center)
            line(scale(lower),y,scale(upper),y,c,3)
            for x in (lower,upper):
                line(scale(x),y-5,scale(x),y+5,c,2)
            rect(scale(center)-5,y-5,10,10,c,1)
            text(964,y+6,fmt(center),17,c,"end",650)
            text(1074,y+6,f"[{fmt(lower)}, {fmt(upper)}]",16,ink,"middle")
    text(34,847,"灰点为同一种子内的配对差，方块和线段为均值与描述性 t 区间。前五行先在四种顺序内平均。",16,gray)
    text(34,879,"正值有利于 ResponseAdam。顺序训练的 FOGO 接收真实域边界。混合流打乱四域数据，全程只有一个任务。",16,gray)
    buf.append("</svg>")
    doc="\n".join(buf)
    ElementTree.fromstring(doc)
    (out/"paired.svg").write_text(doc+"\n")


if __name__=="__main__":
    make()
