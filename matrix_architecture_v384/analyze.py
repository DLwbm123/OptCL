"""Match identical Office-Home split, seed and order between the two architectures."""
import json
from pathlib import Path
from statistics import mean,median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_architecture_v384 import records as r
from matrix_external_v381.analyze import dump, average, keys
from matrix_stream_v382.analyze import summarize


def collect(partial=False):
    p=r.validate()
    data,counts,domains={},[],[]
    for i,(o,s,a) in enumerate(p["jobs"]):
        model="ResNet-18"
        d=p["dataset"]
        prev,g,v,j=r.archived(d,o,s,a)
        tag=dict(dataset=d,model=model,order=o,seed=s,rule=a,version=v,row=j)
        data[model,o,s,a]=summarize(prev,tag,g,counts,domains)
        src=r.out/f"run-{i}.json"
        if partial and not src.exists():
            continue
        new=r.verify(i,src,p)
        tag.update(model=p["model"],version=p["version"],row=i)
        data[p["model"],o,s,a]=summarize(new,tag,r.cells(new,o,s,a),counts,domains)
    if not partial:
        assert len(list(r.out.glob("run-*.json")))==12 and len(data)==24
        assert len(counts)==240 and len(domains)==96
        assert sum(x["steps"] for x in data.values() if x["version"]==384)==70380
    return data,counts,domains


def main():
    data,counts,domains=collect()
    summary,pairs,contrasts,decision=[],[],[],{}
    for m in ("ResNet-18","DeiT-Tiny"):
        for a in r.arms:
            group=[x for x in data.values() if x["rule"]==a and x["model"]==m]
            assert len(group)==6
            summary.append(dict(model=m,rule=a,**average(group),
                                median_s=median(x["seconds"] for x in group),
                                median_ms=median(x["ms_per_step"] for x in group),
                                peak_mib=max(x["peak_mib"] for x in group),
                                state_mib=max(x["state_mib"] for x in group)))
        deltas=[]
        for s in (0,1):
            for o in range(3):
                x,y=data[m,o,s,"response"],data[m,o,s,"continuous"]
                deltas.append(dict(model=m,order=o,seed=s,**{k:x[k]-y[k] for k in keys}))
        pairs.extend(deltas)
        seedmeans=[]
        for label in ("seed0","seed1","order0","order1","order2","all"):
            selected=[z for z in deltas if label in ("all","order"+str(z["order"]),"seed"+str(z["seed"]))]
            row=average(selected)
            if label.startswith("seed"):
                seedmeans.append(row["ap"])
            contrasts.append(dict(model=m,subset=label,**row,n=len(selected),
                                  wins=sum(q["ap"]>1.e-10 for q in selected)))
        q=average(deltas)
        decision[m]=dict(seeds=seedmeans,effect=q["ap"],
                         retention=q["old"]>0 and q["drop"]<0,learning_cost=min(q["learn"],q["last"])<-1,
                         practical=min(seedmeans)>0 and q["ap"]>=1)
    for name,vals in [("runs",list(data.values())),("counts",counts),("domains",domains),
                      ("summary",summary),("pairs",pairs),("contrasts",contrasts)]:
        dump(r.out/(name+".csv"),vals)
    (r.out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    main()
