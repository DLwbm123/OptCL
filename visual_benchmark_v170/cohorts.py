"""Paired CIFAR accuracy at every task endpoint, including the diagonal."""
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

out=Path(__file__).resolve().parent/"results"
labels={"CIFAR-10":(5,"CIFAR-10   /   Class-IL","ResNet-18   ·   DER++   ·   10-way prediction"),
        "CIFAR-100 Task-IL":(10,"CIFAR-100   /   Task-IL","AlexNet   ·   no replay   ·   task ID supplied"),
        "CIFAR-100 Class-IL":(10,"CIFAR-100   /   Class-IL","Reconstruction   ·   ResNet-18   ·   DER++   ·   100-way prediction")}


def color(q,delta):
    t=min(1,abs(q)/(20 if delta else 100))
    start=(245,247,250)
    end=(20,74,119) if not delta else ((0,105,86) if q>=0 else (158,53,24))
    rgb=[round(a*(1-t)+b*t) for a,b in zip(start,end,strict=True)]
    return "#%02x%02x%02x"%tuple(rgb),"#ffffff" if t>.57 else "#122237"


def build():
    values=defaultdict(dict)
    with (out/"tasks.csv").open() as f:
        for v in csv.DictReader(f):
            if v["bench"] in labels:
                key=v["bench"],int(v["task"]),int(v["stage"]),v["optimizer"]
                seed=int(v["seed"])
                assert seed not in values[key]
                values[key][seed]=float(v["acc"])
    cells=[]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1840" height="1400" viewBox="0 0 1840 1400" role="img" aria-labelledby="title desc">',
         '<title id="title">Retention across CIFAR task transitions</title>',
         '<desc id="desc">Rows are tasks being evaluated. Columns are stages completed. The three panels per dataset show the candidate, reference and matched difference in points.</desc>',
         '<rect width="1840" height="1400" fill="white"/>',
         '<g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">']
    ink="#13283d"
    muted="#496074"
    def txt(x,y,s,size=18,col=ink,weight=400,align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{col}" font-weight="{weight}">{escape(str(s))}</text>')
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{c}"/>')
    txt(42,55,"When do old tasks lose accuracy?",37,weight=700)
    txt(42,92,"Read each row from the first time a group is learned to the end. Columns show the number of tasks completed.",22,muted)
    for x,t,c in [(42,"v169    (%)",ink),(644,"FOGO    (%)",ink),(1246,"v169 − FOGO    (points)",ink)]:
        txt(x,147,t,24,c,700)
    for x,delta,marks in [(345,False,[0,25,50,75,100]),(1546,True,[-20,-10,0,10,20])]:
        for k,num in enumerate(marks):
            fill,col=color(num,delta)
            rect(x+51*k,122,49,32,fill)
            txt(x+51*k+24,144,f"{num:+}" if delta and num else num,16,col,600,"middle")
    y=176
    for bench,(n,name,note) in labels.items():
        seeds=sorted(values[bench,1,1,"FOGO"])
        assert seeds
        rect(35,y,1770,46,"#eaf0f5")
        txt(50,y+31,name,23,weight=700)
        txt(480,y+30,note,20,muted)
        txt(1780,y+30,f"{len(seeds)} matched seeds",20,muted,500,"end")
        y+=85
        dx=530/n
        for k in range(3):
            x=78+602*k
            txt(x-13,y-12,"Test",16,muted,500,"end")
            for j in range(n):
                txt(x+(j+.5)*dx,y-12,j+1,17,muted,600,"middle")
                txt(x-13,y+22+32*j,"T"+str(j+1),16,muted,600,"end")
        for t in range(1,n+1):
            for j in range(t,n+1):
                f=values[bench,t,j,"FOGO"]
                a=values[bench,t,j,"v169"]
                assert sorted(f)==sorted(a)==seeds
                d=mean(a[s]-f[s] for s in seeds)
                v=(mean(a.values()),mean(f.values()),d)
                cells.append(dict(bench=bench,task=t,stage=j,n=len(f),v169=v[0],FOGO=v[1],difference=d))
                for k,z in enumerate(v):
                    x=78+602*k+(j-1)*dx
                    fill,col=color(z,k==2)
                    yy=y+(t-1)*32
                    rect(x,yy,dx-2,30,fill)
                    num=f"{z:+.1f}" if k==2 and abs(z)>=.05 else f"{abs(z):.1f}"
                    txt(x+dx/2-1,yy+21,num,16,col,600 if t==j else 400,"middle")
        y+=n*32+31
    txt(42,y+12,"Blue shows accuracy. Rust marks a deficit and green a gain. Differences beyond ±20 points use the darkest shade.",18,muted)
    txt(42,y+40,"Cell means use the same seeds in each pair. The diagonal is initial learning. Blank cells precede learning. Values are rounded independently.",18,muted)
    assert y+40<1395
    svg.append("</g></svg>")
    data="\n".join(svg)+"\n"
    ET.fromstring(data)
    (out/"cifar.svg").write_text(data)
    with (out/"cifar.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cells[0],lineterminator="\n")
        w.writeheader()
        w.writerows({k:round(z,6) if isinstance(z,float) else z for k,z in c.items()} for c in cells)
    assert len(cells)==125


if __name__=="__main__":
    build()
