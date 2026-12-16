"""Descriptive paired differences and leave-one-order or leave-one-seed checks."""
import csv
import html
import math
from collections import defaultdict
from statistics import mean,stdev
from analyze import out,save,keys,bench,modes


def result():
    rows=list(csv.DictReader((out/"paired.csv").open()))
    fixed={z["pair"]:z for z in csv.DictReader((out/"retention-paired.csv").open()) if z["cohort"]=="old"}
    assert len(rows)==len(fixed)
    cols=("ap","af","old","last","learn","end_af","start","first_change","later_change")
    groups=defaultdict(list)
    for r in rows:
        t=fixed[r["pair"]]
        assert all(r[k]==t[k] for k in ("bench","method","order","seed"))
        d={k:float(r[k] if k in r else t[k]) for k in cols}
        n=(4,5,10,10)[bench.index(r["bench"])]
        assert abs(d["ap"]-((n-1)*d["old"]+d["last"])/n)<2e-6
        assert abs(d["old"]-d["start"]-d["first_change"]-d["later_change"])<3e-6
        groups[(r["bench"],r["method"])].append(dict(order=r["order"],seed=r["seed"],**d))
    loo=[]
    summary=[]
    panels=[]
    for b,m in keys:
        group=groups[bench[b],modes[m]]
        if not group:
            continue
        label=dict(bench=bench[b],method=modes[m])
        panels.append((label,group))
        sides=["order","seed"] if b==0 else ["seed"]
        cuts=[]
        for axis in sides:
            for value in sorted({r[axis] for r in group}):
                keep=[r for r in group if r[axis]!=value]
                if keep:
                    cuts.append(dict(**label,omitted=axis,value=value,n=len(keep),
                                     **{k:mean(r[k] for r in keep) for k in cols}))
        loo+=cuts
        for k in cols:
            v=[r[k] for r in group]
            a=[r[k] for r in cuts]
            sign=-1 if k in ("af","end_af") else 1
            summary.append(dict(**label,metric=k,n=len(v),delta=mean(v),sd=stdev(v) if len(v)>1 else "",
                             smallest=min(v),largest=max(v),wins=sum(sign*x>1e-6 for x in v),
                             ties=sum(abs(x)<=1e-6 for x in v),omission_min=min(a) if a else "",
                             omission_max=max(a) if a else ""))
    save("omissions",loo)
    save("sensitivity",summary)
    render(panels)


def render(panels):
    height=235+len(panels)*87
    ink="#162e43"
    muted="#455f77"
    win="#027763"
    loss="#aa492b"
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 1480 {height}">',
         '<title id="t">Final accuracy differences across matched runs</title>',
         '<desc id="d">Each small point is a pair. Diamonds give the mean candidate minus FOGO. The second column covers all tasks except the last.</desc>',
         f'<rect width="1480" height="{height}" fill="white"/>',
         '<g font-family="Arial,Helvetica,sans-serif">']
    def txt(x,y,s,size=18,color=ink,bold=False,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{align}" fill="{color}">{html.escape(s)}</text>')
    def line(x,y,X,Y,c,w=1):
        svg.append(f'<path d="M{x} {y}L{X} {Y}" stroke="{c}" stroke-width="{w}"/>')
    def color(x):
        return win if x>1e-6 else loss if x< -1e-6 else muted
    txt(35,45,"Where do the paired differences come from?",30,ink,True)
    txt(35,79,"v169 minus FOGO in percentage points. Each dot is one matched pair. Diamonds and labels show paired means.",19,muted)
    metrics=[("ap","All tasks"),("old","Old tasks"),("last","Last task")]
    cap=max(abs(row[k]) for _,group in panels for row in group for k,_ in metrics)
    scale=max(5,5*math.ceil(cap/5))
    top=163
    yend=top+87*len(panels)
    for i,(label,group) in enumerate(panels):
        y=top+87*i
        if not i%2:
            svg.append(f'<rect x="28" y="{y}" width="1424" height="87" fill="#f3f7fa"/>')
        txt(40,y+36,label["bench"]+(" *" if label["bench"]=="CIFAR-100 Class-IL" else ""),19,ink,True)
        count=str(len(group))+(" pair" if len(group)==1 else " pairs")
        txt(40,y+63,("No replay" if label["method"]=="plain" else label["method"])+"   ·   "+count,16,muted)
    for j,(k,title) in enumerate(metrics):
        center=427+395*j
        half=142
        txt(center,117,title,21,ink,True,"middle")
        for a in (-1,0,1):
            x=center+a*half
            txt(x,149,(f"{a*scale:+}" if a else "0"),16,muted,False,"middle")
            line(x,top,x,yend,"#92a7b8" if not a else "#dde6ec",1.4 if not a else 1)
        for i,(_,group) in enumerate(panels):
            y=top+i*87+43
            v=[r[k] for r in group]
            avg=mean(v)
            pos=lambda q:center+half*q/scale
            points=sorted(v)
            for a,q in enumerate(points):
                offset=a-(len(points)-1)*.5
                z=y+offset*9+(-11 if offset<=0 else 11)
                line(center,z,pos(q),z,"#cbd6df",1.3)
                svg.append(f'<circle cx="{pos(q)}" cy="{z}" r="4.1" fill="{color(q)}"/>')
            svg.append(f'<path d="M{pos(avg)} {y-8}l8 8 -8 8 -8 -8Z" fill="{ink}" stroke="white" stroke-width="1.4"/>')
            txt(center+218,y+7,f"{avg:+.2f}",19,color(avg),True,"end")
    line(28,top,1452,top,ink,1.6)
    line(28,yend,1452,yend,ink,1.6)
    txt(36,yend+40,"Positive values favor v169. PACS pairs share orders or seeds.  * Supplementary reconstruction of CIFAR-100 Class-IL.",18,muted)
    svg.append("</g></svg>")
    (out/"paired.svg").write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    result()
