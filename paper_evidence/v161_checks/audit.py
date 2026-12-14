"""Post hoc analyses of frozen counts. Does not read or change model parameters."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import csv
import json
import math
import random

out=Path(__file__).resolve().parent
root=out.parents[1]
B="transfer_path_v161b"
C="transfer_confirm_v161c"
D="transfer_backward_v161d"
E="transfer_recheck_v161e"
keys=("old","new","avg","old_within","old_blocked","new_within","new_blocked")


def load(folder):
    return json.loads((root/folder/"lock.json").read_text())


def record(folder,i):
    return json.loads((root/folder/"results"/f"pair-{i:02d}.json").read_text())


def table(folder,file):
    with (root/folder/"results"/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(n,cfg):
    rng=random.Random(cfg["seed_offset"])
    return [rng.choices(range(n),k=n) for _ in range(cfg["draws"])]


def bounds(data,samples,alpha=.05):
    # Empirical quantiles with the same convention as the main tables.
    vals=sorted(sum(data[j] for j in ids)/len(ids) for ids in samples)
    return [vals[math.ceil(p*len(vals))-1] for p in (.5*alpha,1.-.5*alpha)]


def sensitivity(folder):
    cfg=load(folder)
    main=cfg["gate"]["primary"]
    version=cfg["version"]
    x=[r for r in table(folder,"paired") if r["group"]=="vision" and
       r["arm"]==main and r["reference"]=="plain"]
    assert [[int(r["order"]),int(r["seed"])] for r in x]==cfg["pairs"]
    n=len(x)
    assert n==12
    samples=draw(n,cfg)
    intervals=[]
    drop=[]
    for a,b in combinations(range(n),2):
        keep=[k for k in range(n) if k not in (a,b)]
        drop.append(dict(version=version,arm=main,order_a=x[a]["order"],order_b=x[b]["order"],
            **{key:mean(float(x[j][key]) for j in keep) for key in keys[:3]}))
    assert len(drop)==66
    for key in keys[:3]:
        d=[float(r[key]) for r in x]
        low,high=bounds(d,samples)
        r,=[r for r in table(folder,"effects") if r["group"]=="vision" and r["arm"]==main and
            r["reference"]=="plain" and r["metric"]==key]
        assert max(abs(float(r[k])-z) for k,z in zip(("lo","hi"),(low,high)))<1.e-8
        # Two co-primary coordinates, 2.5% miscoverage per two-sided interval.
        l,h=bounds(d,samples,.025) if key in ("old","new") else (None,None)
        intervals.append(dict(version=version,arm=main,metric=key,mean=mean(d),low=low,high=high,
            simultaneous_low=l,simultaneous_high=h,drop_two_min=min(r[key] for r in drop),
            drop_two_max=max(r[key] for r in drop)))
    return drop,intervals


def language(folder):
    cfg=load(folder)
    version=cfg["version"]
    values=[]
    for i in range(3,len(cfg["pairs"])*3+1,3):
        r=record(folder,i)
        assert r["kind"]=="language" and cfg["pairs"][i//3-1]==[r["order"],r["seed"]]
        for arm in dict.fromkeys(("base","plain","relative",cfg["gate"]["primary"])):
            for split in ("old","new"):
                a=r["arms"][arm][split]
                n=a["n"]
                correct=a["correct"]
                rival=a["other"]
                outside=a["outside"]
                internal_wrong=n-correct-rival-outside
                blocked_by_other=a["stolen"]
                blocked_out=a["blocked"]-blocked_by_other
                assert n==300 and a["within"]==correct+a["blocked"]
                assert 0<=blocked_by_other<=rival and 0<=blocked_out<=outside and internal_wrong>=0
                assert correct<=a["restricted"]<=correct+outside
                values.append(dict(version=version,order=r["order"],seed=r["seed"],arm=arm,split=split,n=n,
                    correct=correct,internal_wrong=internal_wrong,rival=rival,outside=outside,within=a["within"],
                    stolen=blocked_by_other,blocked_out=blocked_out,restricted=a["restricted"]))
    agg=[]
    for arm,split in dict.fromkeys((r["arm"],r["split"]) for r in values):
        rows=[r for r in values if (r["arm"],r["split"])==(arm,split)]
        assert len(rows)==12
        columns=list(rows[0])[6:]
        stats={k:mean(100*r[k]/r["n"] for r in rows) for k in columns}
        assert abs(sum(stats[k] for k in ("correct","internal_wrong","rival","outside"))-100.)<1.e-8
        agg.append(dict(version=version,arm=arm,split=split,**stats))
    return values,agg


def constraints(folder):
    cfg=load(folder)
    detail=[]
    counts=[]
    for i in range(1,len(cfg["pairs"])*3+1):
        if i%3==0:
            continue
        r=record(folder,i)
        a=r["actions"]
        for arm in ("fixed","budget"):
            for step in a["sweeps"][arm]["history"]:
                if not step["alternatives"]:
                    continue
                trial=step["alternatives"][0]
                assert trial["share"]==1 and step["solution"]["status"]=="solved"
                sol=step["solution"]
                last=trial["path"][-1]
                y=dict(version=cfg["version"],arm=arm,order=r["order"],seed=r["seed"],kind=r["kind"],
                       position=step["position"],tilt=step["tilt"],prefix=int(trial["prefix"]),
                       accepted=int(trial["accepted"]),actual_share=step["share"])
                for key in ("teacher","pressure"):
                    den=math.radians(step["tilt"])*sol["scale"][key]
                    gap=sol["gains"][key]-sol["floors"][key]
                    assert gap>=-cfg["slack_tolerance"]
                    pred=step["slack"][key]+den*sol["gains"][key]
                    if not trial["prefix"]:
                        actual=None
                    elif key=="teacher":
                        actual=a["final"]["teacher"]-last["teacher"]
                    else:
                        actual=a["steps"]["plain"]["trials"][0]["change"][key]-last["change"][key]
                    y[key+"_linear_slack"]=gap
                    y[key+"_weight"]=sol["weights"][key]
                    y[key+"_predicted"]=pred
                    y[key+"_actual"]=actual
                    y[key+"_pass"]=int(actual>=0.) if actual is not None else None
                assert (trial["prefix"] and y["teacher_pass"] and y["pressure_pass"])==y["accepted"]
                detail.append(y)
    for arm in ("fixed","budget"):
        v=[r for r in detail if r["arm"]==arm]
        valid=[r for r in v if r["prefix"]]
        def n(a,b):
            return sum((r["teacher_pass"],r["pressure_pass"])==(a,b) for r in valid)
        counts.append(dict(version=cfg["version"],arm=arm,full=len(v),failed_prefix=len(v)-len(valid),
            pass_both=n(1,1),failed_teacher=n(0,1),failed_pressure=n(1,0),failed_both=n(0,0),
            teacher_tight=sum(abs(r["teacher_linear_slack"])<=cfg["slack_tolerance"] for r in v),
            pressure_tight=sum(abs(r["pressure_linear_slack"])<=cfg["slack_tolerance"] for r in v),
            teacher_predicted=mean(r["teacher_predicted"] for r in valid),
            teacher_actual=mean(r["teacher_actual"] for r in valid),
            pressure_predicted=mean(r["pressure_predicted"] for r in valid),
            pressure_actual=mean(r["pressure_actual"] for r in valid)))
    return detail,counts


def vision_pairing():
    # The first three cells are from B. The last/relative cell is from D.
    b,d=map(load,(B,D))
    for k in ("pairs","settings","steps","block","angles","tilts","allow_miss","delta_ce",
              "axes","rank","power","max_updates","cap_degrees"):
        assert b[k]==d[k]
    assert b["plans"]["route"]==b["plans"]["tail"]=="ce" and b["plans"]["relative"]=="fit"
    assert d["plans"]["last"]=="last"
    assert b["goals"]["route"]==b["goals"]["relative"]==b["goals"]["tail"]==d["goals"]["last"]
    matched=[]
    diffs=[]
    for i in range(1,37):
        if i%3==0:
            continue
        p,q=record(B,i),record(D,i)
        ident={k:p[k] for k in ("i","kind","order","seed")}
        assert ident.items()<=q.items() and p["initial"]==q["initial"]
        a,z=p["actions"],q["actions"]
        same_scores=all(p["arms"][k]==q["arms"][k] for k in d["replicate"])
        same_path=all(a[k]==z[k] for k in ("start","final","proxy","adam_a","adam_fit"))
        same_path=same_path and all(a["steps"][k]==z["steps"][k] for k in ("plain","relative"))
        same_path=same_path and a["arcs"]["relative"]==z["arcs"]["relative"]
        same=same_path and same_scores
        empty=a["steps"]["plain"]["degrees"]==z["steps"]["plain"]["degrees"]==0
        assert same or empty
        matched.append(dict(**ident,same_counts_and_losses=int(same_scores),same_path_summaries=int(same_path),
                            no_rotation=int(empty),strict_pair=int(same)))
        def rates(obj,arm):
            v=obj["arms"][arm]
            m={}
            for side in ("old","new"):
                for k,suffix in [("correct",""),("within","_within"),("blocked","_blocked")]:
                    m[side+suffix]=100*v[side][k]/v[side]["n"]
            m["avg"]=(m["old"]+m["new"])/2
            return m
        for cell,obj,arm in [("whole_ce",p,"route"),("last_ce",p,"tail"),
                             ("whole_rel",p,"relative"),("last_rel",q,"last")]:
            xs=rates(obj,arm)
            ref=rates(obj,"plain")
            delta={k:xs[k]-ref[k] for k in keys}
            if cell=="whole_rel":
                # This comparison can also be formed using only the single D run.
                dalt,dref=rates(q,"relative"),rates(q,"plain")
                assert all(abs(v-(dalt[k]-dref[k]))<1.e-8 for k,v in delta.items())
            if empty:
                assert all(v==0. for v in delta.values())
            # Both stages independently subtract their own frozen endpoint first.
            diffs.append(dict(**ident,cell=cell,**delta))
    assert len(matched)==24
    write("matching",matched)
    write("cells",diffs)
    tests={"whole_ce":[1,0,0,0],"last_ce":[0,1,0,0],"whole_rel":[0,0,1,0],"last_rel":[0,0,0,1],
        "relative_effect_whole":[-1,0,1,0],"relative_effect_last":[0,-1,0,1],
        "whole_effect_ce":[1,-1,0,0],"whole_effect_rel":[0,0,1,-1],"interaction":[-1,1,1,-1]}
    stats=[]
    for strict in (False,True):
        omit={r["order"] for r in matched if strict and not r["strict_pair"]}
        orders=[k for k,_ in b["pairs"] if k not in omit]
        samples=draw(len(orders),b)
        for name,coef in tests.items():
            for k in keys:
                y=[]
                for order in orders:
                    v=[r[k] for r in diffs if r["order"]==order]
                    assert len(v)==8
                    y.append(sum(a*b for a,b in zip(coef*2,v))/2)
                lo,hi=bounds(y,samples) if k in keys[:3] else (None,None)
                stats.append(dict(n=len(orders),mode="strict" if strict else "all",contrast=name,
                    metric=k,delta=mean(y),lo=lo,hi=hi,positive=sum(z>1.e-8 for z in y),
                    negative=sum(z<-1.e-8 for z in y)))
    write("contrasts",stats)


def run():
    omit,intervals,counts,lang=[],[],[],[]
    for folder in (C,E):
        o,x=sensitivity(folder)
        r,a=language(folder)
        omit.extend(o)
        intervals.extend(x)
        counts.extend(r)
        lang.extend(a)
    write("omit_two",omit)
    write("sensitivity",intervals)
    write("intent_counts",counts)
    write("intent_errors",lang)
    checks,summary=[],[]
    for folder in (D,E):
        individual,summary_rows=constraints(folder)
        checks.extend(individual)
        summary.extend(summary_rows)
    write("conditional_trials",checks)
    write("conditional_summary",summary)
    vision_pairing()


if __name__=="__main__":
    run()
