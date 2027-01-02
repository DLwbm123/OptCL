"""Aggregate paired seed-level differences without treating orders as replicates."""
from pathlib import Path
from statistics import mean, median
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_external_v381.analyze import dump, endpoints, keys, average
from matrix_stream_v382 import records as r


def summarize(res,tag,g,counts,domains):
    for (i,j),(h,n) in g.items():
        counts.append(dict(**tag,stage=i+1,position=j+1,domain=res["info"]["sequence"][j],hits=h,n=n))
    items={k:100*v[0]/v[1] for k,v in g.items()}
    for j,d in enumerate(res["info"]["sequence"]):
        first=items[j,j]
        domains.append(dict(**tag,domain=d,position=j+1,learn=first,end=items[3,j],
                            drop=first-items[3,j],
                            immediate_drop=first-items[j+1,j] if j<3 else None))
    split,full=r.hits(res)
    assert sum(split)==full or "readout_check" in res
    z=res["stages"]
    n=sum(t["steps"] for t in z)
    assert n==r.sizes[tag["dataset"]][3]
    secs=sum(t["secs"]+t["exit_s"] for t in z)
    payload=max(t["history"] for t in z)/2**20
    return dict(**tag,**endpoints(res,g),per_domain_hits=sum(split),pooled_hits=full,steps=n,
                seconds=res["elapsed"],ms_per_step=1000*secs/n,peak_mib=max(t["peak"] for t in z)/2**20,
                state_mib=payload if tag["rule"]!="fogo" else None,
                codebook_mib=payload if tag["rule"]=="fogo" else None,gpu=res["gpu"])


def collect(study,partial=False):
    p=study.validate()
    data,counts,domains={},[],[]
    for d in p["datasets"]:
        for o in range(3):
            for s in p["seeds"]:
                for a in r.roles:
                    res,g,v,i=r.archived(d,o,s,a)
                    tag=dict(dataset=d,order=o,seed=s,rule=a,version=v,row=i)
                    data[d,o,s,a]=summarize(res,tag,g,counts,domains)
    for i,(d,o,s,a) in enumerate(p["jobs"]):
        src=study.out/f"run-{i}.json"
        if partial and not src.is_file():
            break
        res=study.verify(i,src,p)
        tag=dict(dataset=d,order=o,seed=s,rule=a,version=p["version"],row=i)
        assert (d,o,s,a) not in data
        data[d,o,s,a]=summarize(res,tag,r.cells(res,d,o,s,a),counts,domains)
    if not partial:
        new=len(p["jobs"])
        assert len(list(study.out.glob("run-*.json")))==new and len(data)==18*len(p["datasets"])+new
        assert len(counts)==10*len(data) and len(domains)==4*len(data)
        assert sum(x["steps"] for x in data.values() if x["version"]==p["version"])==sum(r.sizes[x[0]][3] for x in p["jobs"])
    return data,counts,domains


def main(study=r):
    p=study.validate()
    data,counts,domains=collect(study)
    added=list(dict.fromkeys(job[3] for job in p["jobs"]))
    comparisons=[("response",x) for x in added+["continuous","fogo"]]
    if "online" in added:
        comparisons.extend([("fogo","online"),("online","continuous")])
    summary,pairs,results,decision=[],[],[],{}
    for d in p["datasets"]:
        decision[d]={}
        for a in list(r.roles)+added:
            group=[x for x in data.values() if x["rule"]==a and x["dataset"]==d]
            assert len(group)==6
            state="codebook_mib" if a=="fogo" else "state_mib"
            summary.append(dict(dataset=d,rule=a,**average(group),
                                median_s=median(x["seconds"] for x in group),
                                median_ms=median(x["ms_per_step"] for x in group),
                                peak_mib=max(x["peak_mib"] for x in group),
                                **{state:max(x[state] for x in group)},
                                devices="/".join(map(str,sorted({x["gpu"] for x in group})))))
        for x,y in comparisons:
            diffs=[]
            for s in p["seeds"]:
                for o in range(3):
                    a,b=data[d,o,s,x],data[d,o,s,y]
                    effect={k:a[k]-b[k] for k in keys}
                    assert abs(effect["ap"]-effect["learn"]+.75*effect["drop"])<1.e-7
                    diffs.append(dict(dataset=d,left=x,right=y,seed=s,order=o,**effect))
            pairs.extend(diffs)
            seedmeans=[]
            for name in ["seed0","seed1","order0","order1","order2","all"]:
                group=[q for q in diffs if name in ("all","seed"+str(q["seed"]),"order"+str(q["order"]))]
                meanrow=average(group)
                results.append(dict(dataset=d,left=x,right=y,subset=name,**meanrow,
                                    pairs=len(group),wins=sum(q["ap"]>1.e-10 for q in group)))
                if name.startswith("seed"):
                    seedmeans.append(meanrow["ap"])
            z=average(diffs)
            assert abs(mean(seedmeans)-z["ap"])<1.e-8
            decision[d][x+"-"+y]=dict(delta=z["ap"],seeds=seedmeans,
                         direction="positive" if min(seedmeans)>1.e-10 else
                                   "negative" if max(seedmeans)<-1.e-10 else "mixed",
                         retention=z["old"]>0 and z["drop"]<0,
                         acquisition_cost=min(z["learn"],z["last"])<-1)
    for f,vals in [("runs",list(data.values())),("counts",counts),("domains",domains),
                   ("summary",summary),("pairs",pairs),("contrasts",results)]:
        dump(study.out/(f+".csv"),vals)
    (study.out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    main()
