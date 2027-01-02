"""Analyze paired seed averages, keeping transitions and stationary training separate."""
from pathlib import Path
from statistics import mean,median
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_transition_v385 import records as r
from matrix_external_v381.analyze import dump, interval, flips


def collect(partial=False):
    p=r.validate()
    runs,counts={},[]
    for i,(seed,o,m,a) in enumerate(p["jobs"]):
        src=r.out/f"run-{i}.json"
        if partial and not src.exists():
            break
        result=r.verify(i,src,p)
        tag=dict(stream="mixed" if o<0 else "transition",seed=seed,order=o,model=m,rule=a)
        grids=[]
        for j,t in enumerate(result["stages"]):
            z=[]
            for d,h in zip(t["test_domains"],t["hits"]):
                counts.append(dict(row=i,**tag,stage=j+1,step=t["step"],
                                   domain=r.names[d],hits=h,n=r.test[d]))
                z.append(100*h/r.test[d])
            grids.append(z)
        end=grids[-1]
        if o<0:
            measures={"early"+str(j+1):mean(t) for j,t in enumerate(grids[:-1])}
        else:
            first=[x[j] for j,x in enumerate(grids)]
            drop=mean(first[:3])-mean(end[:3])
            measures=dict(old=mean(end[:3]),last=end[-1],worst_old=min(end[:3]),
                          nominal_learn=mean(first),net_drop=drop)
            assert abs(mean(end)-mean(first)+.75*drop)<1.e-8
        runs[seed,o,m,a]=dict(row=i,**tag,ap=mean(end),**measures,
                              online_train=100*result["online_hits"]/result["samples"],
                              seconds=result["elapsed"],state_mib=result["history"]/2**20,
                              gpu_peak_mib=result["peak"]/2**20)
    if not partial:
        assert len(list(r.out.glob("run-*.json")))==len(runs)==160
        assert len(counts)==128*10+32*16
    return runs,counts


def contrasts(runs):
    pairs,seeds,effects,summary=[],[],[],[]
    for stream in ("transition","mixed"):
        metrics=["ap","online_train"]
        if stream=="transition":
            metrics+=["old","last","worst_old","nominal_learn","net_drop"]
            orders=range(4)
        else:
            metrics+=["early1","early2","early3"]
            orders=[-1]
        group=[]
        for s in r.seeds:
            for o in orders:
                for m in r.models:
                    x,y=runs[s,o,m,"response"],runs[s,o,m,"continuous"]
                    group.append(dict(stream=stream,seed=s,order=o,model=m,
                                      **{k:x[k]-y[k] for k in metrics}))
        pairs.extend(group)
        for m in r.models+["both"]:
            include=r.models if m=="both" else [m]
            for a in r.arms:
                pool=[x for x in runs.values()
                      if x["model"] in include and x["rule"]==a and x["stream"]==stream]
                assert len(pool)==len(orders)*len(include)*8
                summary.append(dict(stream=stream,model=m,rule=a,**{k:mean(x[k] for x in pool) for k in metrics},
                                    median_s=median(x["seconds"] for x in pool),
                                    peak_mib=max(x["gpu_peak_mib"] for x in pool),
                                    state_mib=max(x["state_mib"] for x in pool)))
            rows=[]
            for s in r.seeds:
                slot=[q for q in group if q["seed"]==s and q["model"] in include]
                assert len(slot)==len(orders)*len(include)
                rows.append(dict(stream=stream,seed=s,model=m,
                                 **{k:mean(x[k] for x in slot) for k in metrics}))
            seeds.extend(rows)
            for k in metrics:
                x=[q[k] for q in rows]
                lo,hi=interval(x)
                effects.append(dict(stream=stream,model=m,metric=k,n=len(x),delta=mean(x),
                                    lo=lo,hi=hi,wins=sum(v>1.e-10 for v in x),p_flip=flips(x)))
    return pairs,seeds,effects,summary


def main():
    runs,counts=collect()
    pairs,seeds,effects,summary=contrasts(runs)
    for k,rows in (("runs",list(runs.values())),("counts",counts),("pairs",pairs),
                   ("seeds",seeds),("contrasts",effects),("summary",summary)):
        dump(r.out/(k+".csv"),rows)
    def row(k,m="both",stream="transition"):
        return next(x for x in effects if x["model"]==m and x["metric"]==k and x["stream"]==stream)
    main_ap=row("ap")
    decision=dict(primary=main_ap,stationary=row("ap",stream="mixed"),
                  practical=main_ap["delta"]>=1 and all(row("ap",m)["delta"]>0 for m in r.models),
                  confirmed=main_ap["delta"]>0 and main_ap["p_flip"]<=.05,
                  retention=row("old")["delta"]>0 and row("net_drop")["delta"]<0,
                  learning_cost=min(row("last")["delta"],row("nominal_learn")["delta"])<-1)
    (r.out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    main()
