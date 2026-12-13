"""Rebuild the paired development tables. No data or GPU needed."""
import csv
import json
import math
from pathlib import Path
import runpy
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
prior=runpy.run_path(str(root.parent/"transfer_consensus_v157/analyze.py"))
score=prior["score"]
cfg=json.loads((root/"lock.json").read_text())
arms=cfg["arms"]
gate=cfg["gate"]
eps=gate["eps"]
primary=gate["primary"]
reference=gate["reference"]
targets=("teacher","new","memory","safe_in","teacherL","teacherR")
compare=("old","new","avg","old_cross","old_within","new_within","new_cross","new_vs_old",
         "risk_cross","check_cross","old_ce_gain","old_linear","old_remainder",
         "new_loss_gain","new_raw","check_loss_gain","check_raw","teacher_gain","M","I","R",
         "robust_objective","new_in_only","new_out_only","new_both","new_cross_won",
         "new_cross_lost","new_won","new_lost","cross_mean","cross_gap")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def validate(tag,plan,name,solutions):
    rec=plan["records"][name]
    cap=plan["capacity"]
    ref=plan["records"][reference]["written"]
    d=rec["written"]
    proof=plan["bounds"].get(name,{})
    assert set(d)==set(targets)
    assert 0<=rec["active"]<=plan["planes"] and 0<=rec["changed"]<=plan["planes"]
    assert rec["norm_error"]<1.e-5 and rec["numeric_error"]<1.e-7*(1.+max(map(abs,d.values())))
    if rec["accepted"]:
        assert rec["native"]<=0. and rec["fallback"]=="none"
        if name!="fixed":
            assert min(d["teacher"],d["new"])>=0.
        for k in d:
            assert d[k]==rec["gain"][k]
    if name in arms[7:]:
        assert proof
        if name!="free":
            assert d["teacher"]>=ref["teacher"]
        if name=="joint":
            assert d["memory"]>=ref["memory"]
        if name=="split_teacher":
            assert all(d[k]>=ref[k] for k in ("teacherL","teacherR"))
        if name=="local":
            assert rec["release"]==0.
        if not proof["degenerate"]:
            assert proof["lower"]<=proof["upper"]+eps
            if rec["accepted"]:
                assert abs(rec["objective"]-proof["lower"])<eps
            assert rec["objective"]<=proof["upper"]+eps
        if name==primary and rec["accepted"]:
            assert rec["robust_objective"]>=plan["records"]["local"]["robust_objective"]-eps
    T=cap["teacher"] or 1.
    assert abs((d["teacher"]-ref["teacher"])/T+rec["release"]-rec["restore"])<eps
    solutions.append(dict(**tag,arm=name,accepted=rec["accepted"],fallback=rec["fallback"],
        planes=plan["planes"],active=rec["active"],changed=rec["changed"],
        norm_error=rec["norm_error"],numeric_error=rec["numeric_error"],native=rec["native"],
        written_norm=rec["written_norm"],teacher=d["teacher"],reference=ref["teacher"],
        retention=d["teacher"]/ref["teacher"] if ref["teacher"] else None,
        released=rec["release"],restored=rec["restore"],robust=rec["robust"],
        objective=rec["objective"],robust_objective=rec["robust_objective"],
        gap=proof["upper"]-rec["objective"] if "upper" in proof else None,
        **{k:proof.get(k) for k in ("lower","upper","relaxation","partial","options","feasible",
            "overflow","source","teacher_price","seconds","degenerate","iterations")}))
    return dict(teacher_gain=d["teacher"],T=d["teacher"]/T,N=d["new"]/(cap["new"] or 1.),
        M=d["memory"]/(cap["memory"] or 1.),I=d["safe_in"]/(cap["safe_in"] or 1.),
        R=rec["robust"],cross_mean=rec["mean_cross"],cross_gap=rec["mean_cross"]-rec["robust"],
        robust_objective=rec["robust_objective"],release=rec["release"],
        restore=rec["restore"],changed=rec["changed"],active=rec["active"])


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
        resources.append(dict(**tag,**cal,**p["memory"],pricing_s=p["pricing_s"],
            allocation_s=p["allocation_s"],
            **{k:v for k,v in d.items() if k.endswith("seconds") or k=="peak_mib"},
            **{k+"_"+f:diag[k][f] for k in ("check","new") for f in ("cosine","tangent","capacity")}))
        base=d["arms"]["base"]
        origin=score(base,base,d["kind"])
        geometry={a:validate(tag,p,a,solvers) for a in arms[1:]}
        geometry["base"]={k:0. for k in geometry[reference]}
        for name in arms:
            obs=d["arms"][name]
            s=score(obs,base,d["kind"])
            additions={}
            for key in ("check","new"):
                x=diag[key]
                assert x["originally_won"]==base[key]["cross"]
                cap,raw=x["capacity"],x["raw"][name]
                assert cap>=0 and abs(x["fractions"][name]-(raw/cap if cap else 0.))<eps
                additions[key+"_linear"]=x["fractions"][name]
                additions[key+"_raw"]=raw
                additions[key+"_nonlinear"]=s[key+"_loss_gain"]-raw
            if name!="base":
                r=p["records"][name]
                if not r["accepted"]:
                    assert obs==d["arms"][r["fallback"]]
                if r["changed"]==0:
                    assert obs==d["arms"][reference]
            old_linear=diag["old_linear"][name]
            ce_gain=origin["old_ce"]-s["old_ce"]
            result=dict(**s,**additions,old_ce_gain=ce_gain,old_linear=old_linear,
                old_remainder=ce_gain-old_linear,**geometry[name],
                **{"delta_"+k:s[k]-origin[k] for k in prior["metrics"]})
            assert all(math.isfinite(x) for x in result.values())
            pairs.append(dict(**tag,arm=name,**result))
    return pairs,solvers,resources


def groups(pairs):
    yield "all",pairs
    for cohort in cfg["cohorts"]:
        sub=[r for r in pairs if r["cohort"]==cohort]
        yield cohort,sub
        for m in cfg["settings"]:
            yield cohort+"_"+m,[r for r in sub if r["kind"]==m]
    for m in cfg["settings"]:
        yield m,[r for r in pairs if r["kind"]==m]
    for o,_ in cfg["pairs"]:
        yield str(o),[r for r in pairs if r["order"]==o]


def run():
    pairs,solvers,resources=rows()
    summary,contrasts=[],[]
    for group,block in groups(pairs):
        main={r["i"]:r for r in block if r["arm"]==primary}
        for arm in arms:
            subset=[r for r in block if r["arm"]==arm]
            assert len(subset)==len(main)
            summary.append(dict(group=group,arm=arm,n=len(subset),**prior["summarize"](subset)))
            if arm==primary:
                continue
            diff={}
            for k in compare:
                vals=[main[r["i"]][k]-r[k] for r in subset]
                diff[k]=mean(vals)
                diff[k+"_up"]=sum(v>eps for v in vals)
                diff[k+"_down"]=sum(v< -eps for v in vals)
            contrasts.append(dict(group=group,against=arm,n=len(subset),**diff))
    results={(r["group"],r["arm"]):r for r in summary}
    verdict={}
    for cohort,orders in cfg["cohorts"].items():
        means={m:results[cohort+"_"+m,primary]["delta_avg"] for m in cfg["settings"]}
        scores={o:results[str(o),primary]["delta_avg"] for o in orders}
        avg=results[cohort,primary]["delta_avg"]
        passed=(avg>eps and sum(v>eps for v in means.values())>=gate["positive_models"]
                  and sum(v>eps for v in scores.values())>=gate["positive_orders"])
        diff={r["against"]:r for r in contrasts if r["group"]==cohort}
        p,f=diff[reference],diff[gate["unconstrained"]]
        audits=[r for r in solvers if r["cohort"]==cohort and r["arm"]==primary]
        assert len(audits)==9
        verdict[cohort]=dict(delta_avg=avg,models=means,orders=scores,exploration_pass=passed,
            retained=sum(r["teacher"]>=r["reference"] for r in audits),
            exchanges=sum(min(r["released"],r["restored"])>eps for r in audits),
            fallbacks=sum(not r["accepted"] for r in audits),
            old_vs_pool=p["old"],new_cross_vs_pool=p["new_cross"],
            desired_tradeoff=p["old"]>=-eps and p["new_cross"]>eps,
            old_vs_free=f["old"],new_cross_vs_free=f["new_cross"],
            new_cross_advantage_vs_matched={k:diff[k]["new_cross"] for k in gate["same_cost"]})
    for name,data in (("paired",pairs),("solver",solvers),("resources",resources),
                      ("summary",summary),("contrasts",contrasts)):
        save(name,data)
    (out/"decision.json").write_text(json.dumps(verdict,indent=2,allow_nan=False)+"\n")
    for cohort,info in verdict.items():
        print(cohort,info)


if __name__=="__main__":
    run()
