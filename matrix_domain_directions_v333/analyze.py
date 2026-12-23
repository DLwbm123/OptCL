"""Cluster the two orders within each seed and preserve stage, model and seed detail."""
import itertools
import json
import math
from pathlib import Path
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import score,write,read

out=here/"results"
metrics=("ap","old","end_loss","learn","last","worst","worst_old","af","first")
main="end_loss"


def summarize(diffs):
    values=[x[main] for x in diffs]
    n=len(values)
    mu=mean(values)
    # Exact sign-flip reference on paired seed averages. Ties count against extremity.
    reference=sum(abs(sum(a*b for a,b in zip(values,t)))>=abs(sum(values))-1.e-10
                  for t in itertools.product((-1,1),repeat=n))/2**n
    sd=stdev(values) if n>=2 else None
    cutoff={2:12.706205,3:4.302653,4:3.182446,5:2.776445,6:2.570582}.get(n)
    half=None if cutoff is None else cutoff*sd/math.sqrt(n)
    return dict(n=n,mean=mu,sd=sd,lo=mu-half if half is not None else None,
                hi=mu+half if half is not None else None,
                flip_p=reference,D_wins=sum(d<0 for d in values),
                AP_wins=sum(x["ap"]>0 for x in diffs))


def read_jobs(limit):
    p=read(here/"plan.json")
    rows,cells,checks=[],[],[]
    for i,job in enumerate(p["jobs"][:limit]):
        rec=read(out/f"run-{i}.json")
        assert rec["version"]==p["version"] and rec["parameters"]==p["parameters"]
        assert rec["job"]==job and rec["rule"]==p["rules"][i] and rec["device"]==7
        _,m,o,s=job
        assert rec["model"]==p["models"][m] and (rec["order"],rec["seed"])==(o,s)
        base=dict(row=i,model=rec["model"],order=o,seed=s,rule=rec["rule"])
        summary=score(rec)
        assert abs(summary["ap"]-summary["learn"]+.75*summary["end_loss"])<1.e-10
        final=rec["stages"][-1]
        values=[100*h/n for h,n in zip(final["hits"],final["total"],strict=True)]
        summary.update(worst=min(values),worst_old=min(values[:-1]))
        first=rec["stages"][0]
        if i%4==0:
            control=rec
        assert rec["job"]==control["job"] and control["rule"]=="true"
        assert rec["sequence"]==control["sequence"]
        assert first["hits"]==control["stages"][0]["hits"]
        assert first["checks"]["prior_stats"]==control["stages"][0]["checks"]["prior_stats"]
        for j,stage in enumerate(rec["stages"]):
            c=stage["checks"]
            assert c["blocks"]==(21,52)[m] and c["steps"]==c["min_steps"]==stage["steps"]
            assert c["totals"]["history"]==(c["steps"]*c["blocks"] if j else 0)
            assert len(c.get("dual",[]))==(0 if j else 1)
            assert all(math.isfinite(v) for v in c["totals"].values())
            for field in ("nparam","total","steps","state"):
                assert stage[field]==control["stages"][j][field]
            for k,(h,n) in enumerate(zip(stage["hits"],stage["total"],strict=True)):
                cells.append(dict(**base,stage=j+1,task=k+1,domain=rec["sequence"][k],
                                  hits=h,total=n,percent=100*h/n))
            if j:
                d=c["direction"]
                assert d["blocks_updated"]==c["blocks"]*c["steps"]
                passed=max(d[t] for t in ("length_error","work_error","spectrum_error"))<.001
                issues=c.get("roundoff_failures",[])
                assert (not issues)==passed==c.get("roundoff_pass",True)
                for fault in issues:
                    assert fault["shape"]==[1,192] and fault["index"]==0
                    assert fault["row"][0]>0 and max(fault["row"][1:3])<.001
                    assert fault['peaks'][2]<.001 and max(fault['peaks'][:2])>=.001
                    assert all(math.isfinite(x) for x in fault["row"]+fault["peaks"])
                if not passed:
                    assert m==1 and d['spectrum_error']<.001
                assert all(math.isfinite(v) for v in d.values())
                assert d["target_sq"]>0 and (d["changed_sq"]==0)==(i%4==0)
                checks.append(dict(**base,stage=j+1,**d,extra=c["endpoint_bytes"],matched=int(passed),
                                   rejected=int(sum(f["row"][0] for f in issues)),
                                   max_ideal=max([v for f in issues for v in f["row"][1:3]] or [0.]),
                                   max_rounding=max([f["row"][3] for f in issues] or [0.]),
                                   relative_change=math.sqrt(d["changed_sq"]/d["target_sq"])))
        rows.append(dict(**base,**summary,seconds=rec["elapsed"],
                         peak=max(x["peak"] for x in rec["stages"]),
                         state=max(x["state"] for x in rec["stages"])))
    return rows,cells,checks


def results(seed_count=6,save=True):
    p=read(here/"plan.json")
    assert 1<=seed_count<=6 and len(p["seeds"])==6
    active=p["seeds"][:seed_count]
    rows,cells,checks=read_jobs(16*seed_count)
    pairs,groups,seeds,desc,means=[],[],[],[],[]
    for j in range(0,len(rows),4):
        r=rows[j]
        for x in rows[j+1:j+4]:
            assert x["rule"]!="true" and (x["order"],x["seed"],x["model"])==(r["order"],r["seed"],r["model"])
            pairs.append(dict(model=r["model"],order=r["order"],seed=r["seed"],against=x["rule"],
                              **{k:r[k]-x[k] for k in metrics}))
    for model in p["models"]:
        for rule in p["controls"]:
            subset=[x for x in rows if x["model"]==model and x["rule"]==rule]
            assert len(subset)==2*seed_count
            means.append(dict(model=model,rule=rule,**{k:mean(x[k] for x in subset) for k in metrics}))
        for alt in p["controls"][1:]:
            detail=dict(model=model,against=alt)
            group=[x for x in pairs if x["model"]==model and x["against"]==alt]
            for o in p["orders"]:
                selected=[x for x in group if x["order"]==o]
                desc.append(dict(**detail,order=o,**{k:mean(t[k] for t in selected) for k in metrics}))
            cluster=[]
            for seed in active:
                items=[x for x in group if x["seed"]==seed]
                assert sorted(t["order"] for t in items)==p["orders"]
                by_seed=dict(**detail,seed=seed,**{k:mean(t[k] for t in items) for k in metrics})
                seeds.append(by_seed)
                cluster.append(by_seed)
            avgs={k:mean(t[k] for t in cluster) for k in metrics}
            extra=summarize(cluster)
            common=avgs["ap"]>0 and avgs["old"]>0 and min(avgs["learn"],avgs["last"])>=-1
            if alt=="endpoint":
                cond=avgs[main]<0 and extra["D_wins"]>=4
            else:
                cond=avgs[main]<=-1.5 and extra["D_wins"]>=5
            valid=all(t["matched"] for t in checks if t["model"]==model and t["rule"] in ("true",alt))
            groups.append(dict(**detail,**avgs,**extra,practical=bool(common and cond) if seed_count==6 else None,
                               matched=bool(valid),passed=bool(common and cond and valid) if seed_count==6 else None))
    value=0.
    for j,row in enumerate(sorted(groups,key=lambda t:t["flip_p"])):
        value=max(value,min(1.,(len(groups)-j)*row["flip_p"]))
        row["holm"]=value
    audit={key:max(x[key] for x in checks) for key in ("length_error","work_error","spectrum_error")}
    audit.update({key:int(sum(x[key] for x in checks)) for key in ("blocks_updated","fallback","zero_gradient","zero_target")})
    audit["rejected"]=sum(t["rejected"] for t in checks)
    audit["affected_runs"]=len({x["row"] for x in checks if not x["matched"]})
    for rule in p["controls"]:
        items=[x for x in checks if x["rule"]==rule]
        audit["relative_"+rule]=math.sqrt(sum(x["changed_sq"] for x in items)/sum(x["target_sq"] for x in items))
    for g in means+groups:
        print(g["model"],g.get("rule",g.get("against")),*[round(g[k],4) for k in metrics[:6]],
              g.get("D_wins",""),g.get("practical",""))
    print(audit)
    if save:
        assert seed_count==6
        for name,data in (("runs",rows),("stages",cells),("checks",checks),("pairs",pairs),
                          ("seeds",seeds),("by_order",desc),("summary",groups),("averages",means)):
            write(out,name,data)
        (out/"decision.json").write_text(json.dumps(dict(audit=audit,rows=len(rows),steps=len(rows)*780,
            tests=groups,all_pass=all(x["passed"] for x in groups)),indent=2,allow_nan=False)+"\n")
    return groups


if __name__=="__main__":
    results()
