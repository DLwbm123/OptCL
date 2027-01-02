"""Reconstruct the five shared-head tasks, before and after final trainer work."""
from statistics import mean,median
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_replay_v386 import records as r
from matrix_external_v381.analyze import dump, flips, interval


keys=("ap","full","old","last","learn","net_drop","af_all","af_old","worst_old")


def collect(partial=False):
    p=r.validate()
    records={(s,"fogo"):(r.previous(p,s),170,p["archive_rows"][s-1]) for s in p["seeds"]}
    for j,(s,a) in enumerate(p["jobs"]):
        src=r.out/f"run-{j}.json"
        if partial and not src.exists():
            break
        records[s,a]=(r.verify(j,src,p),386,j)
    data,counts={},[]
    for (s,a),(v,version,row) in sorted(records.items()):
        g=r.cells(v,s,a)
        tag=dict(rule=a,seed=s,source=version,row=row)
        for (i,j),h in g.items():
            counts.append(dict(**tag,stage=i+1,position=j+1,hits=h,n=2000))
        end=[g[4,j]/20 for j in range(5)]
        learn=[g[j,j]/20 for j in range(5)]
        drop=mean(learn[:4])-mean(end[:4])
        m=v["metrics"]
        af=100*mean(m[f"final/forgetting_t{j}"] for j in range(4))
        full=100*m["final/acc_full"]
        assert abs(mean(end)-mean(learn)+.8*drop)<1.e-8
        z=v["stages"]
        data[s,a]=dict(**tag,ap=mean(end),full=full,post_delta=full-mean(end),old=mean(end[:4]),
                       last=end[4],learn=mean(learn),net_drop=drop,af_all=100*m["cl/forgetting"],
                       af_old=af,worst_old=min(end[:4]),steps=sum(t["steps"] for t in z),
                       seconds=v["elapsed"],gpu=v["gpu"],peak_mib=max(t["peak"] for t in z)/2**20,
                       state_mib=max(t["history"] for t in z)/2**20 if a!="fogo" else None,
                       replay_mib=max(t["buffer_bytes"] for t in z)/2**20 if a!="fogo" else None)
    if not partial:
        assert len(data)==20 and len(counts)==300 and len(list(r.out.glob("run-*.json")))==15
        assert sum(x["steps"] for x in data.values() if x["source"]==386)==118500
    return data,counts


def main():
    data,counts=collect()
    summary,pairs,overall,decision=[],[],[],{}
    for a in (*r.arms,"fogo"):
        group=[x for x in data.values() if x["rule"]==a]
        assert len(group)==5
        summary.append(dict(rule=a,**{k:mean(q[k] for q in group) for k in keys},
                            median_seconds=median(x["seconds"] for x in group),
                            devices="/".join(str(i) for i in sorted({q["gpu"] for q in group})),
                            peak_mib=max(x["peak_mib"] for x in group)))
    for a in ("continuous","restart","fogo"):
        paired=[dict(seed=s,against=a,**{k:data[s,"response"][k]-data[s,a][k] for k in keys})
                for s in (1,2,3,4,5)]
        pairs.extend(paired)
        for k in keys:
            x=[q[k] for q in paired]
            lo,hi=interval(x)
            overall.append(dict(against=a,metric=k,delta=mean(x),lo=lo,hi=hi,p_flip=flips(x),
                                wins=sum(v>1.e-10 for v in x)))
        avg={k:mean(q[k] for q in paired) for k in keys}
        decision[a]=dict(ap=avg["ap"],full=avg["full"],
                         retention=avg["old"]>0 and avg["net_drop"]<0,
                         cost=min(avg["last"],avg["learn"])<-1,
                         practical=avg["ap"]>=1 and sum(q["ap"]>1.e-10 for q in paired)>=4)
    for name,vals in [("runs",list(data.values())),("counts",counts),("summary",summary),
                      ("pairs",pairs),("contrasts",overall)]:
        dump(r.out/(name+".csv"),vals)
    (r.out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    main()
