"""Decompose held-out changes and test fixed terminal comparisons."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
prior=here.parent/"matrix_retention_v171"
read=lambda p:json.loads(p.read_text())
keys=("hit","within","cross","margin","pair")
cohorts=("recent","old","new")


def save(name,rows):
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def summarize(group):
    return {k:mean(r[k] for r in group) for k in keys}


def analyze():
    plan=read(here/"plan.json")
    base=read(prior/"plan.json")
    assert plan["frozen"] and plan["jobs"]==[j for j in base["jobs"] if j[1]=="path"]
    seeds=[j[0] for j in plan["jobs"]]
    assert len(set(seeds))==len(seeds)==2
    rows=[]
    motion=[]
    results=[]
    decomposed=[]
    changes=[]
    matches=[]
    for idx,job in enumerate(plan["jobs"]):
        seed,rule=job
        actual=read(out/f"run-{idx}.json")
        first=read(prior/"results"/f"run-{base['jobs'].index(job)}.json")
        assert actual["rule"]==rule and actual["gpu"]==5
        assert actual["job"]==first["job"] and actual["info"]==first["info"]
        assert len(actual["stages"])==5
        for t,(x,y) in enumerate(zip(actual["stages"],first["stages"],strict=True),1):
            assert x["stage"]==y["stage"]==t and x["steps"]==1420
            assert all(x[k]==y[k] for k in ("replayed","stored_groups","lr","epochs"))
            assert [v["old_samples"] for v in x["observations"]]==[v["old_samples"] for v in y["observations"]]
            assert x["grid"]==y["grid"],(seed,t,"held-out grid changed")
            assert max([x["checks"]["signature"]]+x["checks"]["errors"])<1e-4
            matches.append(dict(seed=seed,stage=t,endpoints=t,matching_hits=True,matching_replay=True))
            if t==1:
                continue
            observations=x["readouts"]
            assert [z["step"] for z in observations]==[0]+plan["at_steps"]
            assert [r["hits"] for r in observations[-1]["views"]["actual"]]==[r["hits"] for r in x["grid"]]
            for z in observations:
                step=z["step"]
                tag=dict(seed=seed,stage=t,step=step)
                if step:
                    assert list(z["views"])==plan["views"]
                    assert z["norm_error"]<1e-4
                    motion.append(dict(**tag,**{k:z[k] for k in ["displacement","relative","top","norm_error"]}))
                else:
                    assert list(z["views"])==["entry"]
                scores={}
                for view,cells in z["views"].items():
                    assert len(cells)==t
                    values=[]
                    for i,c in enumerate(cells,1):
                        assert i==c["task"] and (c["gap_current"] is None)==(i==t)
                        assert 0<=c["hits"]<=c["within"]<=1000
                        assert c["hits"]+c["cross"]==c["within"]
                        s=dict(hit=c["hits"]/10,within=c["within"]/10,cross=c["cross"]/10,
                               margin=c["gap"],pair=c["gap_pair"])
                        assert all(math.isfinite(v) for v in s.values())
                        rows.append(dict(**tag,view=view,task=i,current=c["gap_current"],**s))
                        values.append(s)
                    for name,group in zip(cohorts,[values[-2:-1],values[:-1],values[-1:]],strict=True):
                        score=scores[name,view]=summarize(group)
                        results.append(dict(**tag,view=view,cohort=name,**score))
                if not step:
                    entry=scores
                    continue
                for name in cohorts:
                    orig=entry[name,"entry"]
                    now=scores[name,"actual"]
                    a=scores[name,"start_bn"]
                    b=scores[name,"start_params"]
                    for k in keys:
                        theta=.5*(a[k]-orig[k]+now[k]-b[k])
                        bn=.5*(b[k]-orig[k]+now[k]-a[k])
                        assert abs(theta+bn-now[k]+orig[k])<1e-6
                        decomposed.append(dict(**tag,cohort=name,metric=k,start=orig[k],end=now[k],
                                               change=now[k]-orig[k],parameters=theta,buffers=bn,
                                               interaction=now[k]-a[k]-b[k]+orig[k]))
                    for view in plan["views"][1:]:
                        vals={k:scores[name,view][k]-now[k] for k in keys}
                        changes.append(dict(**tag,view=view,cohort=name,**vals))
    assert len(matches)==10 and len(motion)==32 and len(rows)==812
    summary=[]
    verdict={}
    for step in plan["at_steps"]:
        for view in plan["views"][1:]:
            row=dict(step=step,view=view)
            for name in cohorts:
                part=[v for v in changes if v["view"]==view and v["step"]==step and v["cohort"]==name]
                assert len(part)==8
                row.update({name+"_"+k:x for k,x in summarize(part).items()})
                for s in seeds:
                    subset=[a["hit"] for a in part if a["seed"]==s]
                    assert len(subset)==4
                    row[name+"_"+str(s)]=mean(subset)
            summary.append(row)
            if step==1420 and view in ("half","flatten","sharpen"):
                verdict[view]=dict(both=all(row["recent_"+str(s)]>0 for s in seeds),
                                   old=row["recent_hit"]>=2-1e-8,new=row["new_hit"]>=-1-1e-8)
    passed=[k for k,v in verdict.items() if all(v.values())]
    decision={"tests":verdict,"passed":passed,"pairs":8,"cells":len(rows)}
    for name,values in [("tasks",rows),("cohorts",results),("shifts",changes),("summary",summary),
                        ("decomposition",decomposed),("motion",motion),("checks",matches)]:
        save(name,values)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    for row in summary:
        if row["step"]==1420:
            print(row["view"],*(f"{k}={row[k]:+.3f}" for k in
                  ["recent_hit","old_hit","new_hit","recent_within","recent_margin"]))


if __name__=="__main__":
    analyze()
