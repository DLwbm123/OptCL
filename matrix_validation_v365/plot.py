"""A paired, per-seed view with separate learning and retention columns."""
import csv
from html import escape
from pathlib import Path
import math
from statistics import mean
from xml.etree import ElementTree

out=Path(__file__).resolve().parent/"results"


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def make():
    def keep(r):
        return r["order"] in ("both","0") and r["candidate"]=="window"
    c={(r["group"],r["control"],r["metric"]):r
       for r in read("contrasts.csv") if keep(r)}
    s=[r for r in read("seed_differences.csv") if keep(r)]
    setups=[("transformer","DeiT-Tiny  /  顺序训练",["none","reset","fresh1","carry01","adam"]),
            ("cnn","ResNet-18  /  顺序训练",["none","reset","adam"]),
            ("mixed","DeiT-Tiny  /  混合训练",["none","weak","adam"])]
    names=dict(none="无历史修正",reset="每窗重设参考",fresh1="fresh1",carry01="carry01",adam="Adam",weak="弱约束 0.3")
    lo=math.floor(min([-1.]+[float(x["lower"]) for (_,_,m),x in c.items() if m=="ap"]+[float(r["ap"]) for r in s]))
    hi=math.ceil(max([1.]+[float(x["upper"]) for (_,_,m),x in c.items() if m=="ap"]+[float(r["ap"]) for r in s]))
    start,end=309,765
    def scale(x):
        return start+(x-lo)/(hi-lo)*(end-start)
    ink="#132E41"
    gray="#486374"
    pos,neg="#007C71","#AF4634"
    def color(x):
        return pos if x>0 else (neg if x<0 else gray)
    def num(v):
        return f"{v:+.2f}".replace("-","−")
    body=[]
    def text(x,y,label,size=16,fill=ink,weight=400,align="start"):
        body.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{align}">{escape(label)}</text>')
    def line(x,y,x2,y2,stroke="#D9E3E9",width=1):
        body.append(f'<line x1="{x:.2f}" x2="{x2:.2f}" y1="{y}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"/>')
    text(35,43,"PACS  |  v364 相对各对照的准确率差",26,ink,700)
    text(35,75,"每个小点是一颗种子的配对差。顺序训练先平均正逆序。单位为百分点，向右为改善。",16,gray)
    y=100
    for g,caption,controls in setups:
        ismix=g=="mixed"
        body.append(f'<rect x="24" y="{y}" width="1152" height="40" rx="5" fill="#EDF3F6"/>')
        text(35,y+26,caption,17,ink,700)
        text(530,y+26,"终点 AP 差及 95% t 区间",15,gray,600,"middle")
        text(836,y+26,"ΔAP",15,gray,600,"end")
        for j,lbl in enumerate(("第 1 轮","第 5 轮","第 10 轮") if ismix else ("旧域","末域","首学")):
            text(945+105*j,y+26,lbl,15,gray,600,"end")
        y+=41
        ticks=sorted(set([lo,0,hi]+[i for i in range(lo+1,hi) if i%max(1,math.ceil((hi-lo)/5))==0 and min(i-lo,hi-i)>=(hi-lo)/9]))
        for a in ticks:
            line(scale(a),y,scale(a),y+len(controls)*47,"#7D96A6" if a==0 else "#E5EDF1",1.4 if a==0 else 1)
            text(scale(a),y+len(controls)*47+17,str(a).replace("-","−"),13,gray,400,"middle")
        for ctrl in controls:
            ys=y+24
            r=c[g,ctrl,"ap"]
            sample=[float(d["ap"]) for d in sorted(s,key=lambda a:a["seed"]) if d["group"]==g and d["control"]==ctrl]
            val=float(r["delta"])
            assert len(sample)==5 and abs(mean(sample)-val)<1e-8
            text(38,ys+6,names[ctrl],16,ink,500)
            left,right=scale(float(r["lower"])),scale(float(r["upper"]))
            line(left,ys,right,ys,color(val),2)
            for t in (left,right):
                line(t,ys-4,t,ys+4,color(val),1.5)
            for i,d in enumerate(sample):
                body.append(f'<circle cx="{scale(d):.2f}" cy="{ys+(i-2)*4}" r="3.6" fill="white" stroke="{color(d)}" stroke-width="1.5"/>')
            x=scale(val)
            body.append(f'<polygon points="{x-7},{ys} {x},{ys-7} {x+7},{ys} {x},{ys+7}" fill="{color(val)}" stroke="white"/>')
            text(836,ys+6,num(val),17,color(val),700,"end")
            for j,m in enumerate(("epoch1","epoch5","epoch10") if ismix else ("old","last","learn")):
                d=float(c[g,ctrl,m]["delta"])
                text(945+105*j,ys+6,num(d),16,color(d),500,"end")
            y+=47
            line(35,y,1164,y,"#EBF0F2")
        y+=34
    text(35,y+2,"菱形为均值。区间只描述五颗种子上的波动。数据来自开发留出集，未在正式测试集选择配置。",15,gray)
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{y+30}" viewBox="0 0 1200 {y+30}" '
         'font-family="Inter, Arial, PingFang SC, Microsoft YaHei, sans-serif">'
         '<title>v364 配对结果</title><rect width="100%" height="100%" fill="white"/>'
         + '\n'.join(body)+'</svg>\n')
    ElementTree.fromstring(svg)
    (out/"paired.svg").write_text(svg)


if __name__=="__main__":
    make()
