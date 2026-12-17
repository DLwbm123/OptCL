"""Summarize all 28 independent trajectories once, with pairs and terminal task scores."""
from pathlib import Path
from statistics import mean,stdev
from html import escape
from decimal import Decimal, ROUND_HALF_UP
import csv
import json

here=Path(__file__).resolve().parent
out=here/"results"
other=here.parent/"matrix_direction_attribution_v217"/"results"
labels={"reference":"FOGO","restore":"Signed / total","age":"Count / total",
        "work":"Match work","length":"Match length","fit":"Signed / fit","age_fit":"Count / fit"}
models={"cnn":"ResNet-18","transformer":"DeiT-Tiny"}


def values(folder):
    assert (folder/"decision.json").exists()
    rows=list(csv.DictReader((folder/"runs.csv").open()))
    cells=list(csv.DictReader((folder/"cells.csv").open()))
    assert len(cells)==len(rows)*55
    def key(r):
        return r["model"],r["role"],int(r["order"]),int(r["seed"])
    groups={key(r):{} for r in rows}
    for c in cells:
        k=(int(c["stage"]),int(c["task"]))
        assert k not in groups[key(c)] and int(c["total"])==500
        groups[key(c)][k]=int(c["hits"])/5.
    ans={}
    for r in rows:
        g=groups[key(r)]
        y=[g[10,j] for j in range(1,11)]
        learn=mean(g[j,j] for j in range(1,11))
        forget=mean(max(g[k,j] for k in range(j,11))-y[j-1] for j in range(1,10))
        a=dict(ap=mean(y),af=forget,learn=learn,early=mean(y[:5]),last=y[-1],old=mean(y[:-1]))
        assert all(abs(a[k]-float(r[k]))<1.e-6 for k in a)
        ans[key(r)]=dict(**a,**{f"t{i}":z for i,z in enumerate(y,1)})
    return ans


def aggregate():
    a=values(other)
    b=values(out)
    shared=set(a)&set(b)
    assert len(shared)==12 and all(a[k]==b[k] for k in shared)
    rows=a|b
    assert len(rows)==28
    pairs=json.loads((here/"plan.json").read_text())["pairs"]
    summary=[]
    for model in models:
        refs=[rows[model,"reference",o,s] for o,s in pairs]
        for role in labels:
            sample=[rows[model,role,o,s] for o,s in pairs]
            delta=[p["ap"]-q["ap"] for p,q in zip(sample,refs,strict=True)]
            summary.append(dict(model=model,role=role,n=len(sample),
                                **{k:mean(r[k] for r in sample) for k in sample[0]},
                                **{k+"_sd":stdev(r[k] for r in sample) for k in ("ap","af")},
                                delta_ap=mean(delta),delta_1=delta[0],delta_2=delta[1]))
    with (out/"matched.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
        w.writeheader()
        for row in summary:
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})
    return summary


def number(x,d=2):
    return str(Decimal(str(round(x,7))).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP))


def draw(rows):
    ink="#122e42"
    quiet="#486173"
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="952" viewBox="0 0 1360 952">',
           '<title>Terminal accuracy by arrival order in two paired streams per architecture</title>',
           '<rect width="1360" height="952" fill="#f8fafb"/>',
           '<g font-family="Helvetica Neue, Arial, sans-serif" fill="#122e42">']
    def label(x,y,text,n=17,bold=False,color=ink,anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" '
                     f'font-size="{n}" text-anchor="{anchor}" fill="{color}">{escape(text)}</text>')
    def box(x,y,w,h,fill,r=0):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    def shade(v):
        t=max(0.,min(1.,v/100.))**.82
        return "#"+"".join(f"{round(a+(b-a)*t):02x}" for a,b in
                           zip((236,244,248),(12,87,113),strict=True))
    label(35,46,"Which tasks survive the full sequence?",31,True,anchor="start")
    label(35,78,"CIFAR-100 development   /   10 tasks of 10 classes   /   no replay   /   all seen classes at inference",18,color=quiet,anchor="start")
    label(1315,45,"2 paired streams per model",17,True,quiet,"end")
    for i,(model,name) in enumerate(models.items()):
        sub=[r for r in rows if r["model"]==model]
        assert len(sub)==7
        y=101+384*i
        box(24,y,1312,365,"#ffffff",12)
        label(42,y+33,name,23,True,anchor="start")
        label(1052,y+30,"Final accuracy by task, in arrival order (%)",17,True)
        box(36,y+47,1287,36,"#e1ebf2",3)
        label(45,y+71,"Update",16,True,anchor="start")
        for x,text in ((285,"AP ↑"),(430,"AF ↓"),(550,"Learn"),(645,"First 5"),(739,"Δ AP")):
            label(x,y+71,text,16,True)
        for j in range(10):
            label(816+50*j,y+71,"T"+str(j+1),15,True)
        for n,r in enumerate(sub):
            z=y+86+39*n
            if n%2==0:
                box(37,z,1285,38,"#f3f7f9")
            label(46,z+25,labels[r["role"]],17,True if n==0 else False,anchor="start")
            for x,k,op in ((285,"ap",max),(430,"af",min)):
                best=r[k]==op(t[k] for t in sub)
                label(x,z+25,number(r[k])+" ± "+number(r[k+"_sd"]),16,best)
            for x,k in ((550,"learn"),(645,"early")):
                label(x,z+25,number(r[k]),17)
            d=r["delta_ap"]
            diff="—" if r["role"]=="reference" else ("+" if d>0 else "")+number(d)
            label(739,z+25,diff,17,True,"#06684d" if d>0 else ("#97422e" if d<0 else quiet))
            for j in range(10):
                v=r[f"t{j+1}"]
                box(792+j*50,z+1,48,36,shade(v),3)
                label(816+j*50,z+24,number(v,1),15,False,"white" if v>=47 else ink)
    label(35,895,"AP and AF show mean ± sample SD. Learn is mean accuracy when each task is first learned. First 5 uses T1–T5 at the end.",16,color=quiet,anchor="start")
    label(35,922,"Δ AP is paired against FOGO in points. Bold marks the highest AP and lowest AF separately. Darker cells indicate higher accuracy.",16,color=quiet,anchor="start")
    parts.append("</g></svg>")
    (out/"matched.svg").write_text("\n".join(parts)+"\n")


if __name__=="__main__":
    draw(aggregate())
