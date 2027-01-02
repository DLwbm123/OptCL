"""Audit raw counts, aggregate orders within seeds and retain the fresh-seed subset."""
import csv
from itertools import product
import json
import math
from statistics import mean, median, stdev
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matrix_external_v381.records import validate, verify, cells, out, saved, arms, hits

keys=("ap","old","last","learn","old_learn","drop","af","worst_old","micro")
subsets={"all":(0,1,2,3,4),"new":(2,3,4),"original":(0,1)}


def dump(path,rows):
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(x):
    """Descriptive paired t interval. Only the seed averages enter here."""
    n=len(x)
    critical={2:12.7062047364,3:4.3026527297,5:2.7764451052,8:2.364624251}
    radius=critical[n]*stdev(x)/math.sqrt(n)
    return mean(x)-radius,mean(x)+radius


def flips(x):
    observed=abs(sum(x))
    extreme=sum(abs(sum(v*s for v,s in zip(x,signs)))>=observed-1.e-10
                for signs in product((-1,1),repeat=len(x)))
    return extreme/2**len(x)


def endpoints(r,g):
    h={k:100*v[0]/v[1] for k,v in g.items()}
    end=[h[3,j] for j in range(4)]
    first=[h[j,j] for j in range(4)]
    drop=mean(first[:3])-mean(end[:3])
    af=100*r["metrics"]["cl/forgetting"]
    assert abs(mean(end)-mean(first)+.75*drop)<1.e-7
    assert abs(100*r["metrics"]["cl/bwt"]+drop)<1.e-7 and af>=drop-1.e-7
    return dict(ap=mean(end),old=mean(end[:3]),last=end[-1],learn=mean(first),
                old_learn=mean(first[:3]),drop=drop,af=af,worst_old=min(end[:3]),
                micro=100*sum(g[3,j][0] for j in range(4))/sum(g[3,j][1] for j in range(4)))


def collect(partial=False):
    plan=validate()
    records=dict(saved())
    for i,job in enumerate(plan["jobs"]):
        path=out/f"run-{i}.json"
        if partial and not path.exists():
            break
        assert tuple(job) not in records
        records[tuple(job)]=verify(i,path,plan)
    data,counts,details,pack={},[],[],[]
    for (o,s,a),r in sorted(records.items()):
        tag=dict(order=o,seed=s,rule=a,source=r["version"],row=r["row"])
        grid=cells(r,plan,o,s,a)
        for (i,j),(h,n) in grid.items():
            counts.append(dict(**tag,stage=i+1,position=j+1,domain=plan["orders"][o][j],hits=h,n=n))
        values={k:100*h/n for k,(h,n) in grid.items()}
        for j,d in enumerate(plan["orders"][o]):
            learn=values[j,j]
            end=values[3,j]
            details.append(dict(**tag,position=j+1,domain=d,n=grid[3,j][1],learn=learn,
                                after_next=values.get((j+1,j)),end=end,drop=learn-end,
                                immediate_drop=learn-values[j+1,j] if j<3 else None))
        split,full=hits(r)
        audit=r.get("readout_check",{})
        pack.append(dict(**tag,split=sum(split),full=full,difference=full-sum(split),
                         flips=audit.get("changed_predictions"),max_error=audit.get("max_logit_error"),
                         within=r.get("precision_check",{}).get("native_within")))
        z=r["stages"]
        step=sum(t["steps"] for t in z)
        secs=sum(t["secs"]+t["exit_s"] for t in z)
        assert step==5865
        data[o,s,a]=dict(**tag,**endpoints(r,grid),steps=step,seconds=r["elapsed"],
                         ms_per_step=1000*secs/step,peak_mib=max(t["peak"] for t in z)/2**20,
                         state_mib=max(t["history"] for t in z)/2**20 if a!="fogo" else None,
                         codebook_mib=max(t["history"] for t in z[:3])/2**20 if a=="fogo" else None)
    if not partial:
        assert len(list(out.glob("run-*.json")))==57
        assert len(data)==75 and len(counts)==750 and len(details)==300
        assert sum(r["steps"] for r in data.values() if r["source"]==381)==334305
    return data,counts,details,pack


def average(rows):
    return {k:mean(x[k] for x in rows) for k in keys}


def contrasts(data,comparators):
    pairs,byseed,tests,decision=[],[],[],{}
    for alt in comparators:
        rows=[]
        for s in range(5):
            for o in range(3):
                x,y=data[o,s,"response"],data[o,s,alt]
                effect={k:x[k]-y[k] for k in keys}
                assert abs(effect["ap"]-effect["learn"]+.75*effect["drop"])<1.e-7
                rows.append(dict(left="response",right=alt,seed=s,order=o,**effect))
        pairs.extend(rows)
        seeds=[]
        for s in range(5):
            group=[x for x in rows if x["seed"]==s]
            assert len(group)==3
            seeds.append(dict(left="response",right=alt,seed=s,**average(group)))
        byseed.extend(seeds)
        av={}
        for sub,ss in subsets.items():
            group=[x for x in seeds if x["seed"] in ss]
            av[sub]=average(group)
            for k in keys:
                x=[r[k] for r in group]
                lo,hi=interval(x)
                tests.append(dict(left="response",right=alt,subset=sub,metric=k,n=len(x),
                                  delta=mean(x),lo=lo,hi=hi,p_flip=flips(x),
                                  wins=sum(q>1.e-10 for q in x),ties=sum(abs(q)<=1.e-10 for q in x)))
        a=av["all"]
        vals=[x["ap"] for x in seeds]
        new=[x["ap"] for x in seeds if x["seed"] in subsets["new"]]
        old_gain=a["old"]>0 and a["drop"]<0
        d=dict(ap=a["ap"],new_ap=mean(new),seeds=vals,ap_positive=sum(q>1.e-10 for q in vals),
               old_improved=old_gain,learning_cost=min(a["learn"],a["last"])<-1,
               new_learning_cost=min(av["new"]["learn"],av["new"]["last"])<-1)
        if alt in ("sign","reset"):
            d["directional"]=a["ap"]>0 and d["ap_positive"]>=4 and mean(new)>0 and old_gain
        if alt=="continuous":
            d["practical_new"]=min(new)>0 and mean(new)>=1
        decision[alt]=d
    primary=sorted([r for r in tests if r["subset"]=="all" and r["metric"]=="ap"
                    and r["right"] in ("sign","reset")],key=lambda x:x["p_flip"])
    assert len(primary)==2
    adjusted=0.
    for i,r in enumerate(primary):
        adjusted=min(1.,max(adjusted,(2-i)*r["p_flip"]))
        r["holm_two_mechanisms"]=adjusted
    return pairs,byseed,tests,decision


def main():
    plan=validate()
    data,counts,details,pack=collect()
    summary=[]
    for sub,ss in subsets.items():
        for a in ("continuous","sign","reset","response","fogo"):
            group=[x for x in data.values() if x["rule"]==a and x["seed"] in ss]
            assert len(group)==3*len(ss)
            av=[mean(r["ap"] for r in group if r["seed"]==s) for s in ss]
            summary.append(dict(subset=sub,rule=a,seeds=len(ss),**average(group),
                                sd_seed_ap=stdev(av),median_s=median(r["seconds"] for r in group),
                                peak_mib=max(r["peak_mib"] for r in group),
                                median_ms=median(r["ms_per_step"] for r in group),
                                state_mib=max(r["state_mib"] for r in group) if a!="fogo" else None,
                                codebook_mib=max(r["codebook_mib"] for r in group) if a=="fogo" else None))
    pairs,byseed,tests,decision=contrasts(data,plan["comparators"])
    for name,rows in [("runs",list(data.values())),("counts",counts),("domains",details),
                      ("readouts",pack),("summary",summary),("pairs",pairs),
                      ("seeds",byseed),("contrasts",tests)]:
        dump(out/(name+".csv"),rows)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    main()
