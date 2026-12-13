"""Evaluate the predeclared cohorts, transfer chain and fixed controls, with paired comparisons."""
import csv
import json
import math
from pathlib import Path
import runpy
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
previous=runpy.run_path(str(root.parent/"transfer_memory_v155/analyze.py"))
cfg=json.loads((root/"lock.json").read_text())
arms=cfg["arms"]
gate=cfg["gate"]
eps=gate["eps"]
primary=gate["primary"]
probe=("check","new")
metrics=("old","old_within","old_cross","old_vs_new","new","new_within","new_cross",
         "new_vs_old","avg","risk_cross","check_cross","old_ce","new_ce")


def save(label,rows):
    with (out/(label+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(obs,base,kind):
    vals=previous["readout"](obs,base,kind)
    old=obs["old"]
    assert old["correct"]<=old["cross"]<=old["vs_new"]<=old["n"]
    for key in ["cross","vs_new","within"]:
        assert old[key]-base["old"][key]==old[key+"_won"]-old[key+"_lost"]
        for tail in ("","_won","_lost"):
            vals["old_"+key+tail]=100*old[key+tail]/old["n"]
    for key in ("risk","check","new","old"):
        vals[key+"_loss_gain"]=base[key]["cross_loss"]-obs[key]["cross_loss"]
        assert obs[key]["cross_loss"]>=0
    assert all(math.isfinite(x) for x in vals.values())
    return vals


def verify(tag,name,rec,cert,plan):
    fr=rec["fraction"]
    assert 0<=rec["active"]<=plan["planes"] and rec["norm_error"]<1e-5
    assert not rec["accepted"] or rec["native"]<=0.
    assert rec["debit"]>=0
    actual=None
    if cert:
        assert 0.<=cert["lower"]<=cert["upper"]<=1.+eps
        if cert["degenerate"]:
            assert rec["actual"]==0.
        else:
            actual=min(fr["teacher"],fr["new"])
            assert actual>=0 or not rec["accepted"]
            if name!="maximin":
                append=["safe_in","effective"]+([] if name=="no_memory" else ["memory"])
                actual+=sum(min(0.,fr[x]) for x in append)
            assert abs(actual-cert["lower"])<1.e-4
    return dict(**tag,arm=name,accepted=rec["accepted"],planes=plan["planes"],
         active=rec["active"],changed_pool=rec["vs_pool"],changed_reference=rec["vs_reference"],
         actual_norm=rec["actual"],error=rec["norm_error"],native=rec["native"],
         lower=cert.get("lower"),upper=cert.get("upper"),iters=cert.get("iterations"),
         gap=cert["upper"]-cert["lower"] if cert else None,objective=actual,
         debit=rec["debit"],pooled=rec["pooled"],
         **{k:fr[k] for k in ("teacher","new","memory","safe_in","safe_out","effective")})


def rows():
    pairs,solvers,resources=[],[],[]
    assert len(list(out.glob("pair-??.json")))==18
    assert sorted(i for lane in cfg["lanes"] for i in lane)==list(range(1,19))
    for i in range(1,19):
        d=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert d["split"]=="development" and d["i"]==i
        assert [d["order"],d["seed"]]==cfg["pairs"][(i-1)//3]
        assert d["kind"]==cfg["settings"][(i-1)%3]
        assert d["steps"]==cfg["steps"]["language" if d["kind"]=="language" else "vision"]
        assert set(d["arms"])==set(arms)
        cohort,=[k for k,v in cfg["cohorts"].items() if d["order"] in v]
        tag=dict(cohort=cohort,**{k:d[k] for k in ("i","kind","order","seed")})
        diag,p=d["diagnostics"],d["plan"]
        cal=p["calibration"]
        assert 0<=cal["gamma"]<=1.+eps
        assert abs(cal["gamma"]*cal["total_uncertainty"]-cal["debt"])<eps
        assert abs(cal["debt"]-max(0.,cal["own"]-cal["other"]))<eps
        assert abs(cal["calibrated_pilots"]-.5*(cal["own"]+cal["other"]-cal["debt"]))<eps
        resources.append(dict(**tag,**cal,**p["memory"],
            **{k:v for k,v in d.items() if k.endswith("seconds") or k=="peak_mib"},
            **{k+"_"+f:diag[k][f] for k in probe for f in ("cosine","tangent","capacity")}))
        base=d["arms"]["base"]
        origin=score(base,base,d["kind"])
        for name in arms:
            s=score(d["arms"][name],base,d["kind"])
            additions={}
            for key in probe:
                x=diag[key]
                assert x["originally_won"]==base[key]["cross"]
                cap,raw=x["capacity"],x["raw"][name]
                assert cap>=0 and abs(x["fractions"][name]-(raw/cap if cap else 0.))<eps
                additions[key+"_linear"]=x["fractions"][name]
                additions[key+"_raw"]=raw
                additions[key+"_nonlinear"]=s[key+"_loss_gain"]-raw
            if name!="base":
                rec=p["records"][name]
                solvers.append(verify(tag,name,rec,p["bounds"].get(name,{}),p))
                if not rec["accepted"]:
                    assert s==origin
                if rec["vs_pool"]==0 and rec["accepted"]==p["records"]["pool"]["accepted"]:
                    assert d["arms"][name]==d["arms"]["pool"]
            pairs.append(dict(**tag,arm=name,**s,**additions,
                    **{"delta_"+k:s[k]-origin[k] for k in metrics}))
    return pairs,solvers,resources


def group_rows(pairs):
    yield "all",pairs
    for cohort in cfg["cohorts"]:
        subset=[r for r in pairs if r["cohort"]==cohort]
        yield cohort,subset
        for m in cfg["settings"]:
            yield cohort+"_"+m,[r for r in subset if r["kind"]==m]
    for m in cfg["settings"]:
        yield m,[r for r in pairs if r["kind"]==m]
    for o,_ in cfg["pairs"]:
        yield str(o),[r for r in pairs if r["order"]==o]


def summarize(block):
    out={}
    for k in block[0]:
        if k not in ("i","order","kind","seed","cohort","arm"):
            out[k]=mean(r[k] for r in block)
    for k in ["old","new","avg","old_within","new_within","new_cross","check_cross","old_cross"]:
        vals=[r["delta_"+k] for r in block]
        out["worst_"+k]=min(vals)
        out["up_"+k]=sum(v>eps for v in vals)
        out["down_"+k]=sum(v< -eps for v in vals)
    out["both_up"]=sum(min(r["delta_old"],r["delta_new"])>eps for r in block)
    out["neither_down"]=sum(min(r["delta_old"],r["delta_new"])>=-eps for r in block)
    return out


def run():
    pairs,solvers,resources=rows()
    summary,comparisons=[],[]
    lookup={}
    for label,block in group_rows(pairs):
        def same(a):
            return [r for r in block if r["arm"]==a]
        group=lookup[label]={}
        for a in arms:
            subset=same(a)
            row=dict(group=label,arm=a,n=len(subset),**summarize(subset))
            summary.append(row)
            group[a]=row
            if a==primary:
                continue
            fields=("old","old_within","old_cross","new","new_within","new_cross","avg","risk_cross",
                    "check_cross","check_linear","new_linear","check_raw","new_raw","check_loss_gain",
                    "new_loss_gain","check_cross_lost","new_cross_lost","new_cross_won","old_vs_new")
            base=same(primary)
            assert [r["i"] for r in base]==[r["i"] for r in subset]
            for k in fields:
                vals=[x[k]-y[k] for x,y in zip(base,subset)]
                comparisons.append(dict(group=label,reference=a,metric=k,difference=mean(vals),
                          larger=sum(v>eps for v in vals),equal=sum(abs(v)<=eps for v in vals),
                          smaller=sum(v< -eps for v in vals)))
    assert lookup["all"][primary]["n"]==18
    def mechanism(label):
        a=lookup[label][primary]
        b=lookup[label][gate["transfer_control"]]
        def better(target,k):
            return a[k]>target[k]+eps
        return dict(linear=all(better(b,k+"_linear") for k in probe),
           actual_loss=all(better(b,k+"_loss_gain") for k in probe),
           accuracy=better(b,"new_cross") and a["avg"]>=b["avg"]-eps,
           over_budget_controls=all(better(lookup[label][ref],k+"_linear")
                      for k in probe for ref in gate["specific_controls"]))
    decision=dict(primary=primary,cohorts={},overall_transfer=mechanism("all"),
                  changed_pool=sum(q["changed_pool"]>0 for q in solvers if q["arm"]==primary),
                  calibrated=sum(q["debt"]>0 for q in resources),
                  no_capacity={k:sum(q[k+"_capacity"]==0 for q in resources) for k in probe})
    for cohort,orders in cfg["cohorts"].items():
        s=lookup[cohort][primary]
        assert s["n"]==9
        models=sum(lookup[cohort+"_"+k][primary]["delta_avg"]>eps for k in cfg["settings"])
        count=sum(lookup[str(o)][primary]["delta_avg"]>eps for o in orders)
        decision["cohorts"][cohort]=dict(increase=s["delta_avg"],models=models,orders=count,
            exploratory=s["delta_avg"]>eps and models>=gate["positive_models"] and count>=gate["positive_orders"],
            transfer=mechanism(cohort))
    for key,t in dict(paired=pairs,summary=summary,solver=solvers,diagnostics=resources,
                      contrasts=comparisons).items():
        save(key,t)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    run()
