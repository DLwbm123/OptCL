"""Paired metrics for multiple order sets. Only distinct seeds count as replicates."""
from pathlib import Path
import math,json,sys
from itertools import product
from statistics import mean,stdev

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_continuous_v361.analyze import score
from matrix_validation_v365.analyze import write,serial,stationary
from matrix_validation_v365.study import units,counts
from matrix_transport_v374.study import validate

out=here/"results"
models=("transformer","cnn")
t7=2.3646242515927844


def get(partial=False):
    plan=validate()
    runs={}
    cells=[]
    for i,job in enumerate(plan["jobs"]):
        path=out/f"run-{i}.json"
        if partial and not path.exists():
            continue
        run=json.loads(path.read_text())
        m,o,s,a=job
        seq=plan["orders"][o if o>=0 else 2]
        assert job==run["job"] and run["row"]==i and run["sequence"]==seq
        assert run["version"]==plan["version"] and run["device"]==4 and run["split"]=="decision"
        assert run["tick"]==(780 if o>=0 else 750) and len(run["stages"])==4
        assert math.isfinite(run["elapsed"]) and run["elapsed"]>0 and 0<=run["max_gram"]<1e-3
        tag=dict(model=m,order=o,seed=s,arm=a,row=i)
        val=[]
        for j,c in enumerate(run["stages"]):
            expected=15*sum(units[n] for n in seq[:j+1]) if o>=0 else (50,250,500,750)[j]
            which=seq[:j+1]if o>=0 else seq
            assert c["tick"]==expected and c["total"]==[counts[n]for n in which]
            assert c["epoch"]==(15 if o>=0 else [1,5,10,15][j])
            assert c["peak"]>0 and c["state"]>0
            val.append([])
            for name,h,n in zip(which,c["hits"],c["total"],strict=True):
                assert type(h)==int and 0<=h<=n
                val[-1].append(100*h/n)
                cells.append(dict(**tag,step=expected,stage=j+1,domain=name,hits=h,n=n))
        if o>=0:
            p=seq.index("photo")
            metrics=dict(**score(val),photo_first=val[p][p],photo_final=val[-1][p],photo_drop=val[p][p]-val[-1][p])
        else:
            metrics=dict(ap=mean(val[-1]),worst=min(val[-1]),epoch1=mean(val[0]),
                         epoch5=mean(val[1]),epoch10=mean(val[2]))
        last=run["stages"][-1]
        metrics.update(micro=100*sum(last["hits"])/sum(last["total"]))
        runs[tuple(job)]=dict(**tag,**metrics,tick=run["tick"],elapsed=run["elapsed"],
                     gram=run["max_gram"],peak_mib=max(z["peak"] for z in run["stages"])/2**20)
    if not partial:
        assert len(runs)==len(plan["jobs"])==len(list(out.glob("run-*.json")))
    return runs,cells


def judge(stats,both):
    lookup={(t["model"],t["control"],t["group"],t["metric"]):t for t in stats}
    def row(m,name="ap",g="all",b="adam"):
        return lookup[m,b,g,name]
    main=next(r for r in both if r["group"]=="all"and r["metric"]=="ap")
    flags=dict(paired=main["delta"]>0 and main["p"]<=.05)
    for m in models:
        flags[m]=row(m)["delta"]>0 and row(m)["positive"]>=6 and row(m,"old")["delta"]>0 and row(m,"last")["delta"]>=-1
        flags[m+"_other"]=row(m,g="other")["delta"]>0
        flags[m+"_mixed"]=row(m,g="mixed")["delta"]>=-.5
    flags["size"]=max(row(m,"old")["delta"]for m in models)>=1
    flags["expand"]=all(flags.values())
    return flags


from matrix_rotation_v373.analyze import get as original,aggregate,overall


def pool(partial=False):
    new,cells=get(partial)
    old,_=original()
    base={k:v for k,v in old.items()if k[3]in ("adam","identity","metric")}
    assert len(base)==240
    for x in base.values():
        x["source"]=373
    for x in new.values():
        x["source"]=374
        d=json.loads((out/f"run-{x['row']}.json").read_text())["diagnostics"]
        seq=d.pop("trace")
        assert len(seq)==d["blocks"]==(x["tick"]-40)//5
        assert sum(v[1]>0 for v in seq)==d["events"]
        assert max(abs(max(0.,1.-4./max(1.e-12,v[0]))-v[1]) for v in seq)<1.e-5
        assert abs(mean(v[2]for v in seq)-d["strength"])<1.e-5
        assert all(0<=v[1]<=1 and -1.e-5<=v[2]<1.0001 for v in seq)
        if d["events"]==0:
            assert d["change_sq"]==0
            row=base[x["model"],x["order"],x["seed"],"adam"]
            assert all(x[k]==row[k]for k in (stationary if x["order"]<0 else serial))
        x.update(d)
    return {**base,**new},cells


def choose(data,p,stats,both):
    proposed=judge(stats,both)
    base={k:r for k,r in data.items()if k[3]in ("adam","identity")}
    _,ctrl,br=aggregate(base,dict(p,primary="identity"))
    _,bb=overall(br,p)
    plain=judge(ctrl,bb)
    def r(m,g,a):
        return next(q for q in stats if q["model"]==m and q["group"]==g and q["control"]==a and q["metric"]=="ap")
    retained=all(r(m,"all","identity")["delta"]>=-.5 for m in models)
    stationary_ok=r("transformer","mixed","identity")["delta"]>=.25
    selective=all(r(m,"other","uniform")["delta"]>0 and
                  r(m,"other","uniform")["positive"]>=6 for m in models)
    proceed=proposed["expand"] and retained and stationary_ok and selective
    return dict(transport=proposed,euclidean=plain,within_tolerance=retained,improved_stationary=stationary_ok,
                allocation=selective,nomination="transport" if proceed else "identity" if plain["expand"] else None,
                external=False),ctrl


def main():
    p=validate()
    data,cells=pool()
    new=[r for r in data.values() if r["source"]==374]
    assert len(new)==112 and len(cells)==1216 and sum(r["tick"] for r in new)==86880
    summary,stats,pairs=aggregate(data,p)
    seq,both=overall(pairs,p)
    flags,ctrl=choose(data,p,stats,both)
    for name,rows in (("counts",cells),("runs",list(data.values())),("summary",summary),("euclidean",ctrl),
                      ("contrasts",stats),("paired",pairs),("both_seeds",seq),("both",both)):
        write(out/(name+".csv"),rows)
    (out/"decision.json").write_text(json.dumps(flags,indent=2)+"\n")
    print(flags)


if __name__=="__main__":
    main()
