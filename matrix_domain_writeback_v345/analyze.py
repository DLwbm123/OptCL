"""Count representability fallbacks at each matrix shape and audit unchanged controls."""
import csv
import json
import math
from pathlib import Path
import sys
from statistics import mean

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domain_directions_v333 import analyze as earlier
from matrix_domain_directions_v333.analyze import read,metrics,summarize


def write(directory,name,rows):
    # Tiny nonzero energy losses and spectrum deviations must survive publication.
    with (directory/(name+".csv")).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(limit,plan,previous):
    dst=here/'results'
    olddir=here.parent/"matrix_domain_directions_v333"/'results'
    indices=[i for i,job in enumerate(previous["jobs"]) if job[1]==1]
    records=[]
    for i in range(limit):
        current=read(dst/f"run-{i}.json")
        base=read(olddir/f"run-{indices[i]}.json")
        assert current["job"]==base["job"] and current["rule"]==base["rule"]
        assert current["sequence"]==base["sequence"] and current["parameters"]==base["parameters"]
        for j,(l,r) in enumerate(zip(current["stages"],base["stages"],strict=True)):
            assert l['total']==r['total']
            if i%4==0 or j==0:
                assert l['hits']==r['hits'] and l['checks']['prior_stats']==r['checks']['prior_stats']
            if not j:
                continue
            audit=l["checks"]
            assert len(audit["realized"])==52 and audit["roundoff_pass"]
            n=0
            for k,vals in enumerate(audit['realized']):
                assert all(math.isfinite(v) for v in vals)
                info=dict(zip(audit["realized_fields"],vals,strict=True))
                assert max(info["result_length"],info["result_work"])<plan["max_error"]
                assert info["steps"]==l["steps"]
                assert info["requested_sq"]>=info["reverted_sq"]>=0.
                n+=int(info["degenerate"]+info["rejected"])
                records.append(dict(row=i,order=current['order'],seed=current['seed'],
                                    rule=current['rule'],stage=j+1,index=k,**info))
            assert n==int(audit["direction"]["fallback"])
    return records


def pooled(items):
    def add(key):
        return sum(x[key] for x in items)
    def high(key):
        return max(x[key] for x in items)
    count=add("steps")
    ratio=(add("degenerate")+add("rejected"))/count
    return dict(n=int(count),degenerate=int(add("degenerate")),rejected=int(add("rejected")),fraction=ratio,
                lost_energy=add("reverted_sq")/max(1.e-30,add("requested_sq")),changed=add("changed_sq"),
                peak_original=max(high("original_length"),high("original_work")),
                peak_uncorrected=max(high("pre_length"),high("pre_work")),
                peak_final=max(high("result_length"),high("result_work")))


def results(seeds=6,save=True):
    assert 1<=seeds<=6 and __debug__
    plan=read(here/"plan.json")
    previous=read(here.parent/"matrix_domain_directions_v333"/"plan.json")
    dst=here/"results"
    earlier.here=here
    earlier.out=dst
    rows,cells,checks=earlier.read_jobs(8*seeds)
    groups=collect(len(rows),plan,previous)
    shapes=sorted({(r["rows"],r["cols"]) for r in groups})
    rule_stats=[]
    summaries=[]
    details=[]
    by_shape=[]
    pairs=[]
    means=[]
    for mode in plan["controls"]:
        items=[v for v in groups if v["rule"]==mode]
        coverage=pooled(items)
        rule_stats.append(dict(rule=mode,**coverage))
        for m,n in shapes:
            by_shape.append(dict(rule=mode,rows=m,cols=n,
                **pooled([x for x in items if (x["rows"],x["cols"])==(m,n)])))
        subset=[v for v in rows if v["rule"]==mode]
        means.append(dict(rule=mode,**{k:mean(v[k] for v in subset) for k in metrics}))
        if mode=="true":
            assert coverage['changed']==coverage['fraction']==0.
            continue
        one=[]
        for seed in plan["seeds"][:seeds]:
            both=[]
            for order in plan["orders"]:
                a,b=([v for v in rows if (v["rule"],v["seed"],v["order"])==(name,seed,order)][0]
                     for name in ("true",mode))
                record=dict(against=mode,seed=seed,order=order,**{k:a[k]-b[k] for k in metrics})
                pairs.append(record)
                both.append(record)
            rec=dict(against=mode,seed=seed,**{k:mean(x[k] for x in both) for k in metrics})
            details.append(rec)
            one.append(rec)
        avg={k:mean(x[k] for x in one) for k in metrics}
        summary=summarize(one)
        common=avg['ap']>0 and avg['old']>0 and min(avg["learn"],avg["last"])>=-1.
        test=(avg["end_loss"]<0. and summary["D_wins"]>=4) if mode=="endpoint" else (
            avg["end_loss"]<=-1.5 and summary["D_wins"]>=5)
        ok=coverage["changed"]>0 and coverage["fraction"]<=plan["max_replacement"]
        summaries.append(dict(against=mode,**avg,**summary,matched=ok,passed=bool(common and test and ok) if seeds==6 else None))
    value=0.
    for i,record in enumerate(sorted(summaries,key=lambda z:z['flip_p'])):
        value=max(value,min(1.,(len(summaries)-i)*record['flip_p']))
        record['holm']=value
    print('controls verified',len(rows),rule_stats)
    if save:
        assert seeds==6
        for name,items in (("runs",rows),("stages",cells),("checks",checks),("seeds",details),
                           ("by_shape",by_shape),("pairs",pairs),("averages",means),("summary",summaries),
                           ("coverage",rule_stats)):
            write(dst,name,items)
        decision=dict(rows=len(rows),steps=sum(x["steps"] for x in groups)/52+sum(
            read(dst/f"run-{i}.json")['stages'][0]['steps'] for i in range(len(rows))),tests=summaries,
            all_pass=all(t["passed"] for t in summaries))
        assert decision["steps"]==37440
        (dst/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')


if __name__=="__main__":
    results()
