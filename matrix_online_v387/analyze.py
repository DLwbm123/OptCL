"""Reduce the staged integer counts. One seed supports no significance test."""
import csv
import json
import math
from statistics import mean
try:
    from .records import arms,streams,out,validate,verify,cells
except ImportError:
    from records import arms,streams,out,validate,verify,cells


def dump(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def reduce(r):
    stream,rule=r["job"]
    g=cells(r)
    m=len(r["stages"])
    final=[g[m-1,j] for j in range(m)]
    learn=[g[j,j] for j in range(m)]
    drop=mean(learn[j]-final[j] for j in range(m-1))
    af=mean(max(g[h,j] for h in range(j,m-1))-final[j] for j in range(m-1))
    path=[mean(g[j,k] for k in range(j+1)) for j in range(m)]
    assert math.isclose(mean(final),mean(learn)-(m-1)/m*drop,abs_tol=1.e-10)
    assert math.isclose(mean(final),path[-1],abs_tol=1.e-10)
    summary=dict(stream=stream,rule=rule,ap=mean(final),old=mean(final[:-1]),last=final[-1],
                 first=final[0],learn=mean(learn),learn_old=mean(learn[:-1]),net_drop=drop,
                 af=af,seen_curve=mean(path),train_at_gradient=r["online"]/500,
                 latest_on_old=r["recent_predictions"]/95 if stream=="split" else None,
                 seconds=r["seconds"],state_mib=r["history"]/2**20,peak_mib=r["peak"]/2**20)
    stages=[dict(stream=stream,rule=rule,stage=j+1,steps=t["step"],loss=t["loss"],seen=path[j],
                 learned=learn[j],final=final[j],net_drop=learn[j]-final[j])
            for j,t in enumerate(r["stages"])]
    counts=[dict(stream=stream,rule=rule,stage=j+1,group=k+1,n=t["n"],hits=v,acc=g[j,k])
            for j,t in enumerate(r["stages"]) for k,v in enumerate(t["hits"])]
    return summary,stages,counts


def collect(partial=False):
    p=validate()
    runs={}
    stages=[]
    counts=[]
    for i,job in enumerate(p["jobs"]):
        f=out/f"run-{i}.json"
        if partial and not f.exists():
            continue
        r=verify(i,f,p)
        sample,ss,cc=reduce(r)
        runs[tuple(job)]=sample
        stages.extend(ss)
        counts.extend(cc)
    if not partial:
        assert len(runs)==6 and len(stages)==90 and len(counts)==795
    return runs,stages,counts


def chart(stages):
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="626" viewBox="0 0 1010 626">',
           '<rect width="1010" height="626" fill="#fff"/>',
           '<g font-family="Arial, sans-serif" fill="#192f49" font-size="13">']
    def label(x,y,s,extra=''):
        lines.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')
    label(32,36,"miniImageNet    /    Online single pass",'font-size="22" font-weight="bold"')
    names=["Adam","ResponseAdam","SPIN-AdamW"]
    colors=["#547294","#007968","#b45622"]
    for j,name in enumerate(names):
        x=570+j*141
        lines.append(f'<path d="M{x},31 h20" stroke="{colors[j]}" stroke-width="3"/>')
        label(x+26,35,name)
    for i,stream in enumerate(streams):
        for j,metric in enumerate(("seen","final")):
            x=73+490*j
            y=110+i*253
            w=398
            h=164
            data=[r for r in stages if r["stream"]==stream]
            n=len(data)//3
            title=("Noise" if not i else "Split")+"    /    "+("Mean over groups seen so far" if not j else "Final accuracy by group")
            label(x,y-22,title,'font-size="15" font-weight="bold"')
            top=max(4,4*math.ceil(max(r[metric] for r in data)/4))
            for q in range(5):
                b=y+h*(1-q/4)
                lines.append(f'<path d="M{x} {b}h{w}" stroke="#d8e1ec"/>')
                label(x-9,b+4,f"{int(top*q/4)}%",'text-anchor="end"')
            dx=w/(n-1)
            for q in range(n):
                if q==0 or (q+1)%(n//5)==0:
                    label(x+q*dx,y+h+20,str(q+1),'text-anchor="middle"')
            for arm,color in zip(arms,colors):
                r=[v for v in data if v["rule"]==arm]
                z=[(x+q*dx,y+h*(1-item[metric]/top)) for q,item in enumerate(r)]
                points=" ".join(f"{u:.1f},{v:.1f}" for u,v in z)
                lines.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.3"/>')
                for u,v in z:
                    lines.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="2.7" fill="{color}"/>')
    label(32,599,"One paired seed. Left panels follow training stage. Right panels use the last model only. Scales vary by panel.")
    lines.append("</g></svg>")
    (out/"curves.svg").write_text("\n".join(lines)+"\n")


def main():
    runs,stages,counts=collect()
    comparisons=[]
    for stream in streams:
        r=runs[stream,"response"]
        for arm in ("continuous","spin"):
            alt=runs[stream,arm]
            delta={k:r[k]-alt[k] for k in ("ap","old","last","first","learn","learn_old","net_drop","af","seen_curve")}
            comparisons.append(dict(stream=stream,reference=arm,**delta,
                                    better_old_and_drop=delta["old"]>0 and delta["net_drop"]<0,
                                    learning_cost=min(delta["learn"],delta["last"])<-1,
                                    wall_ratio=r["seconds"]/alt["seconds"]))
    dump("summary",list(runs.values()))
    dump("stages",stages)
    dump("counts",counts)
    dump("paired",comparisons)
    (out/"decision.json").write_text(json.dumps(comparisons,indent=2,allow_nan=False)+"\n")
    chart(stages)
    print(json.dumps(comparisons,indent=2))


if __name__=="__main__":
    main()
