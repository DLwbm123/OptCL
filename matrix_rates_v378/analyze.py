"""Reproduce all grid means and paired contrasts from integer counts."""
from pathlib import Path
from statistics import mean
import sys
import json
import math

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_rates_v378.check import validate, verify, select, load, rates, views, arms, models, out
from matrix_validation_v365.analyze import write
from matrix_balanced_v375.analyze import desc
from matrix_continuous_v361.analyze import score

seq_cols=("ap","micro","old","last","learn","end_loss","worst_old","worst")
mix_cols=("ap","micro","epoch1","epoch5","epoch10","worst")


def collect(p,partial=False):
    data={}
    cells=[]
    for i,j in enumerate(p["jobs"]):
        path=out/f"run-{i}.json"
        if partial and not path.is_file():
            continue
        r=verify(i,path,p)
        part,m,o,s,a,l=j
        for v in views:
            acc=[]
            for stage,t in enumerate(r["stages"],1):
                names=r["sequence"][:stage] if o>=0 else r["sequence"]
                row=[]
                for d,h,n in zip(names,t["hits"][v],t["total"],strict=True):
                    row.append(h*100/n)
                    cells.append(dict(row=i,view=v,stage=stage,tick=t["tick"],domain=d,hits=h,n=n))
                acc.append(row)
            if o>=0:
                metric=score(acc)
                assert abs(metric["ap"]-metric["learn"]+.75*metric["end_loss"])<1e-9
            else:
                metric=dict(ap=mean(acc[-1]),epoch1=mean(acc[0]),epoch5=mean(acc[1]),
                            epoch10=mean(acc[2]),worst=min(acc[-1]))
            end=r["stages"][-1]
            metric["micro"]=100*sum(end["hits"][v])/sum(end["total"])
            key=part,m,o,s,a,l,v
            assert key not in data
            data[key]=dict(row=i,part=part,model=m,order=o,seed=s,arm=a,rate=l,lr=rates[l],
                           view=v,**metric)
    if not partial:
        assert len(data)==1980 and len(cells)==22176 and len(list(out.glob("run-*.json")))==660
    return data,cells


def orders(group):
    if group=="all":
        return range(4)
    if group=="mixed":
        return [-1]
    return [int(group[1:])]


def columns(g):
    return mix_cols if g=="mixed" else seq_cols


def grid(p,data):
    table=[]
    for part in ("cal","decision"):
        seeds=p["cal"] if part=="cal" else p["seeds"]
        for m in models:
            for g in ("all","mixed","o0","o1","o2","o3"):
                for a in arms:
                    for l in range(3):
                        for v in views:
                            rows=[data[part,m,o,s,a,l,v]for s in seeds for o in orders(g)]
                            table.append(dict(part=part,model=m,group=g,arm=a,rate=l,lr=rates[l],
                                              view=v,n=len(rows),**{k:mean(t[k]for t in rows)for k in columns(g)}))
    return table


def policy_list(choice,m,g):
    """Each line is a named contrast. Any tuning looks up only pre-recorded calibration choices."""
    def pick(arm,view,source="seq"):
        r=choice[m,arm,source,view]
        return (arm,r["rate"],r["view"])
    x,y="identity","adam"
    policies=[]
    for v in (*views,"any"):
        policies.append(("select_"+v,pick(x,v),pick(y,v)))
    policies.append(("raw_vs_any",pick(x,"raw"),pick(y,"any")))
    for v in views[1:]:
        policies.append(("raw_vs_"+v,pick(x,"raw"),pick(y,v)))
    if g in ("all","mixed"):
        if g=="mixed":
            for v in (*views,"any"):
                policies.append(("on_mix_"+v,pick(x,v,"mix"),pick(y,v,"mix")))
        for l in range(3):
            for v in views:
                policies.append((f"same_{l}_{v}",(x,l,v),(y,l,v)))
            for a in arms:
                for v in views[1:]:
                    policies.append((f"effect_{a}_{l}_{v}",(a,l,v),(a,l,"raw")))
    return policies


def analyze(p,data,frozen):
    choice={(r["model"],r["arm"],r["source"],r["constraint"]):r for r in frozen["choices"]}
    assert len(choice)==32
    paired,stats,both,means=[],[],[],[]
    for g in ("all","mixed","o0","o1","o2","o3"):
        by_policy={}
        for m in models:
            for policy,x,y in policy_list(choice,m,g):
                tag=dict(model=m,group=g,policy=policy)
                per=[]
                for s in p["seeds"]:
                    def avg(arm,k):
                        return mean(data[("decision",m,o,s)+arm][k] for o in orders(g))
                    d={k:avg(x,k)-avg(y,k) for k in columns(g)}
                    per.append(dict(**tag,seed=s,**d))
                    by_policy.setdefault((policy,s),[]).append(d)
                paired.extend(per)
                for k in columns(g):
                    def center(arm):
                        return mean(data[("decision",m,o,s)+arm][k] for s in p["seeds"] for o in orders(g))
                    left,right=center(x),center(y)
                    test=desc([r[k]for r in per])
                    assert abs(left-right-test["delta"])<1e-9
                    stats.append(dict(**tag,metric=k,left=left,right=right,**test))
                means.append(dict(**tag,left=x[0],left_lr=rates[x[1]],left_view=x[2],
                                  right=y[0],right_lr=rates[y[1]],right_view=y[2]))
        for policy in sorted(set(t[0]for t in by_policy)):
            for k in columns(g):
                assert all(len(by_policy[policy,s])==2 for s in p["seeds"])
                vals=[mean(t[k]for t in by_policy[policy,s])for s in p["seeds"]]
                both.append(dict(group=g,policy=policy,metric=k,**desc(vals)))
    return means,paired,stats,both


def judge(stats,both):
    def get(t,policy):
        return next(z for z in t if z["policy"]==policy and z["group"]=="all" and z["metric"]=="ap")
    overall=get(both,"select_raw")
    per={m:get([r for r in stats if r["model"]==m],"select_raw")["delta"]for m in models}
    return dict(primary=overall,delta_by_model=per,practical={m:per[m]>=1 for m in models},
                overall_advantage=overall["delta"]>=1 and overall["p"]<=.05 and min(per.values())>0,
                vs_adam_with_readout=get(both,"raw_vs_any"),both_with_readout=get(both,"select_any"))


def main():
    assert __debug__
    p=validate()
    frozen=load(out/"selection.json")
    assert frozen==select(p)
    data,cells=collect(p)
    table=grid(p,data)
    means,paired,stats,both=analyze(p,data,frozen)
    for record in frozen["grid"]:
        g="all" if record["source"]=="seq" else "mixed"
        hit=next(t for t in table if t["part"]=="cal" and t["group"]==g and
                 all(t[k]==record[k] for k in ("model","arm","rate","view")))
        assert math.isclose(hit["ap"],record["cal_ap"],abs_tol=1e-8)
    for label,values in [("counts",cells),("runs",list(data.values())),("grid",table),
                         ("selection",frozen["choices"]),("policies",means),("paired",paired),
                         ("contrasts",stats),("both",both)]:
        write(out/(label+".csv"),values)
    flags=judge(stats,both)
    (out/"decision.json").write_text(json.dumps(flags,indent=2,allow_nan=False)+"\n")
    print(flags)


if __name__=="__main__":
    main()
