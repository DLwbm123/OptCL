"""Recompute unrounded performance and retention from the archived upstream outputs."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_alignment_v379.check import validate, baseline, out, cells, verify, arms

metrics=("ap","old","last","learn","old_learn","drop","af","worst_old","micro")
roles=("fogo","restart","continuous","response")
comparisons=(("response","fogo"),("response","continuous"),("response","restart"),
             ("continuous","restart"),("fogo","restart"),("fogo","continuous"))


def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/f"{name}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(r,p,role,index,counts):
    order,seed=r["job"][2:4]
    g=cells(r,p,order,seed,role)
    tag=dict(order=order,seed=seed,rule=role,source=170 if role=="fogo" else 379,row=index)
    perc={}
    for (i,j),(h,n) in g.items():
        counts.append(dict(**tag,stage=i+1,position=j+1,domain=p["orders"][order][j],hits=h,n=n))
        perc[i,j]=100*h/n
    end=[perc[3,j] for j in range(4)]
    acquired=[perc[t,t] for t in range(4)]
    old=mean(end[:3])
    old_learn=mean(acquired[:3])
    drop=old_learn-old
    ap=mean(end)
    assert abs(ap-mean(acquired)+.75*drop)<1.e-7
    assert abs(100*r["metrics"]["cl/bwt"]+drop)<1.e-7
    af=100*r["metrics"]["cl/forgetting"]
    assert af>=drop-1.e-7
    z=r["stages"]
    return dict(**tag,ap=ap,old=old,last=end[-1],learn=mean(acquired),old_learn=old_learn,
                drop=drop,af=af,worst_old=min(end[:3]),micro=100*sum(g[3,j][0] for j in range(4))/1998,
                steps=sum(i["steps"] for i in z),peak_mib=max(i["peak"]for i in z)/2**20,
                state_mib=max(i["history"] for i in z)/2**20 if role!="fogo" else None,
                seconds=r["elapsed"],gpu=r["gpu"])


def collect(partial=False):
    p=validate()
    data={}
    counts=[]
    for o in range(3):
        for seed in p["seeds"]:
            x=baseline(p,o,seed)
            i=p["base_rows"][o*2+seed]
            data[o,seed,"fogo"]=summarize(x,p,"fogo",i,counts)
    for i,(o,seed,role) in enumerate(p["jobs"]):
        f=out/f"run-{i}.json"
        if partial and not f.exists():
            continue
        x=verify(i,f,p)
        data[o,seed,role]=summarize(x,p,role,i,counts)
    if not partial:
        assert len(data)==24 and len(counts)==240 and len(list(out.glob("run-*.json")))==18
        assert sum(r["steps"]for k,r in data.items()if k[-1]!="fogo")==68040
    return data,counts


def contrasts(data):
    paired=[]
    agg=[]
    for x,y in comparisons:
        rows=[]
        for o in range(3):
            for s in (0,1):
                a,b=data[o,s,x],data[o,s,y]
                d={k:a[k]-b[k]for k in metrics}
                assert abs(d["ap"]-d["learn"]+.75*d["drop"])<1.e-7
                rows.append(dict(left=x,right=y,order=o,seed=s,**d))
        paired.extend(rows)
        for part in ("all","seed0","seed1","order0","order1","order2"):
            z=[a for a in rows if part in ("all","seed"+str(a["seed"]),"order"+str(a["order"]))]
            agg.append(dict(left=x,right=y,block=part,n=len(z),
                            **{k:mean(a[k]for a in z) for k in metrics},
                            wins=sum(a["ap"]>1.e-8 for a in z),ties=sum(abs(a["ap"])<=1.e-8 for a in z),
                            af_lower=sum(a["af"]<-1.e-8 for a in z)))
    return paired,agg


def main():
    data,counts=collect()
    summary=[]
    for rule in roles:
        group=[r for r in data.values() if r["rule"]==rule]
        assert len(group)==6
        timing={} if rule=="fogo" else dict(median_seconds=median(q["seconds"]for q in group),
                      peak_mib=max(q["peak_mib"]for q in group),state_mib=max(q["state_mib"]for q in group))
        summary.append(dict(rule=rule,**{k:mean(q[k]for q in group)for k in metrics},
                            sd_ap=stdev(q["ap"]for q in group),sd_af=stdev(q["af"]for q in group),**timing))
    pairs,agg=contrasts(data)
    results={}
    for competitor in ("fogo","continuous"):
        z={r["block"]:r for r in agg if r["left"]=="response" and r["right"]==competitor}
        delta=z["all"]["ap"]
        seeds=[z["seed"+str(i)]["ap"] for i in (0,1)]
        results[competitor]=dict(delta=delta,seeds=seeds,positive=min(seeds)>0 and delta>0,
                                 practical=min(seeds)>0 and delta>=1)
    write("runs",list(data.values()))
    write("counts",counts)
    write("summary",summary)
    write("pairs",pairs)
    write("contrasts",agg)
    (out/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results)


if __name__=="__main__":
    main()
