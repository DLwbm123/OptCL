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
from matrix_balanced_v375.study import validate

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
        seq=plan["orders"][o] if o>=0 else plan["mixed_order"]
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
        if a=="matched":
            diag=run["diagnostics"]
            assert diag["tick"]==run["tick"] and all(math.isfinite(x)for x in diag.values())
            runs[tuple(job)].update(diag)
    if not partial:
        assert len(runs)==len(plan["jobs"])==len(list(out.glob("run-*.json")))
    return runs,cells


def desc(y):
    n=len(y)
    assert n==8
    q=mean(y)
    p=sum(abs(sum(x*t for x,t in zip(y,b)))>=abs(sum(y))-1e-10 for b in product((-1,1),repeat=n))/2**n
    h=t7*stdev(y)/math.sqrt(n)
    return dict(delta=q,positive=sum(v>1e-10 for v in y),negative=sum(v< -1e-10 for v in y),
                tie=sum(abs(v)<=1e-10 for v in y),lower=q-h,upper=q+h,p=p)


def aggregate(data,plan,partial=False):
    summaries=[]
    contrasts=[]
    pairs=[]
    for m in models:
        for label,orders in (("all",[0,1,2,3]),("other",[0,1]),("prior",[2,3]),("mixed",[-1]),
                         ("o0",[0]),("o1",[1]),("o2",[2]),("o3",[3])):
            cols=stationary if label=="mixed"else serial
            arms=sorted({key[3]for key in data if key[0]==m})
            included={}
            for arm in arms:
                seeds=[s for s in plan["seeds"] if all((m,o,s,arm)in data for o in orders)]
                if not seeds or (not partial and len(seeds)!=8):
                    continue
                included[arm]=seeds
                subset=[data[m,o,s,arm] for o in orders for s in seeds]
                summaries.append(dict(model=m,group=label,arm=arm,seeds=len(seeds),n=len(subset),
                                    **{k:mean(r[k]for r in subset)for k in cols}))
            primary=plan["primary"]
            for ctrl in sorted(set(included)-{primary}):
                unit=[s for s in included.get(primary,[]) if s in included[ctrl]]
                if not unit:
                    continue
                meta=dict(model=m,group=label,candidate=primary,control=ctrl)
                per=[dict(**meta,seed=s,**{k:mean(data[m,o,s,primary][k]-data[m,o,s,ctrl][k]
                        for o in orders)for k in cols})for s in unit]
                pairs.extend(per)
                if len(unit)==8:
                    contrasts.extend(dict(**meta,metric=k,**desc([x[k]for x in per]))for k in cols)
    return summaries,contrasts,pairs


def overall(pairs,plan):
    # Paired mean across both architectures, still eight independent seed draws.
    rows=[]
    for g in ("all","prior","other","mixed"):
        for s in plan["seeds"]:
            hits=[r for r in pairs if r["control"]=="adam"and r["group"]==g and r["seed"]==s]
            assert len(hits)==2 and len({q["model"]for q in hits})==2
            cols=["ap"] if g=="mixed" else ["ap","old","last","learn","end_loss"]
            rows.append(dict(group=g,seed=s,**{c:mean(q[c]for q in hits)for c in cols}))
    result=[]
    for g in ("all","prior","other","mixed"):
        rr=[r for r in rows if r["group"]==g]
        for k in [c for c in rr[0]if c not in ("seed","group")]:
            result.append(dict(group=g,metric=k,**desc([r[k]for r in rr])))
    return rows,result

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
    for b in ("sign","reset","matched"):
        flags[b]=all(row(m,g="other",b=b)["delta"]>0 and row(m,g="other",b=b)["positive"]>=6 for m in models)
    return flags


def main():
    p=validate()
    data,cells=get()
    assert len(data)==256 and len(cells)==2752 and sum(r["tick"] for r in data.values())==198720
    summary,stats,pairs=aggregate(data,p)
    seq,both=overall(pairs,p)
    flags=judge(stats,both)
    boxes=[q for q in data.values()if q["arm"]=="matched"]
    assert len(boxes)==32
    flags["valid_matching"]=all(max(q["length"],q["slope"])<=.001 for q in boxes)
    flags["matched"]=flags["matched"] and flags["valid_matching"]
    for name,rows in (("counts",cells),("runs",list(data.values())),("summary",summary),
                      ("contrasts",stats),("paired",pairs),("both_seeds",seq),("both",both)):
        write(out/(name+".csv"),rows)
    (out/"decision.json").write_text(json.dumps(flags,indent=2)+"\n")
    print(flags)


if __name__=="__main__":
    main()
