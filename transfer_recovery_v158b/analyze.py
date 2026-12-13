"""Paired recovery, reversal and transfer checks for the separate v158b cohorts."""
import csv
import json
import math
from pathlib import Path
import runpy
from statistics import mean

root=Path(globals().get("experiment_root",Path(__file__).resolve().parent))
out=root/"results"
cfg=json.loads((root/"lock.json").read_text())
prior=runpy.run_path(str(root.parent/"transfer_consensus_v157/analyze.py"))
arms=cfg["arms"]
gate=cfg["gate"]
primary,parent,reference=[gate[k] for k in ("primary","parent","reference")]
eps=gate["eps"]
fields=("old","new","avg","old_cross","new_within","new_vs_old","old_within",
        "new_cross_won","new_cross_lost","new_cross","new_won","new_lost",
        "risk_cross_won","risk_cross_lost","risk_cross","check_cross_won","check_cross_lost",
        "check_cross","teacher","teacher_unit","new_unit","memo_unit","cross_robust",
        "risk_repair","check_repair","new_repair","check_preserve","new_preserve",
        "old_linear","old_ce_gain","new_loss_gain","check_loss_gain","objective")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def individual():
    rows,solvers,resources=[],[],[]
    assert len(list(out.glob("pair-??.json")))==18
    assert sorted(i for lane in cfg["lanes"] for i in lane)==list(range(1,19))
    for i in range(1,19):
        d=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert d["i"]==i and d["split"]=="development" and set(d["arms"])==set(arms)
        assert [d["order"],d["seed"]]==cfg["pairs"][(i-1)//3]
        assert d["kind"]==cfg["settings"][(i-1)%3]
        assert d["steps"]==cfg["steps"]["language" if d["kind"]=="language" else "vision"]
        cohort,=[k for k,v in cfg["cohorts"].items() if d["order"] in v]
        tag=dict(cohort=cohort,**{k:d[k] for k in ("i","kind","order","seed")})
        diag,p=d["diagnostics"],d["plan"]
        cap=p["capacity"]
        base=d["arms"]["base"]
        ref=p["records"][reference]["written"]
        assert ref["teacher"]>0.
        alt=p["records"][parent]["written"]
        origin=prior["score"](base,base,d["kind"])
        a,b=p["missed"]["L"],p["missed"]["R"]
        resources.append(dict(**tag,**p["memory"],pricing_s=p["pricing_s"],allocation_s=p["allocation_s"],
            missed_L=a,missed_R=b,**{k:v for k,v in d.items() if k.endswith("seconds") or k=="peak_mib"}))
        missed_full=base["risk"]["n"]-base["risk"]["cross"]
        if missed_full!=a+b:
            # Preserve both observed counts. Only accept a separately replayed batch-layout difference.
            audit=json.loads((out/f"audit-{i}.json").read_text())
            assert d["kind"]=="language" and audit["i"]==i
            assert audit["risk"]["misses"]==missed_full
            assert audit["risk"]["halves"]["misses"]==a+b
            assert audit["risk"]["halves"]["flips"]>=abs(missed_full-a-b)
            for key in ("risk","check","new"):
                assert audit[key]["ce_error"]<1.e-6 and audit[key]["same_groups"]["flips"]==0
        for key in ("check","new"):
            assert base[key]["n"]-base[key]["cross"]==diag["supplement"][key]["missed"]
        for arm in arms:
            obs=d["arms"][arm]
            s=prior["score"](obs,base,d["kind"])
            signals={}
            for key in ("check","new"):
                signals[key+"_repair"]=diag["supplement"][key]["raw"][arm]
                signals[key+"_preserve"]=diag[key]["raw"][arm]
            rec=p["records"].get(arm)
            w=rec["written"] if rec else {k:0. for k in ref}
            proof=p["bounds"].get(arm,{})
            if rec:
                assert rec["norm_error"]<1.e-5
                assert rec["numeric_error"]<1.e-7*(1.+max(map(abs,w.values())))
                assert abs(w["repair"]-.5*(w["repairL"]+w["repairR"]))<eps
                assert abs(rec["restore"]-rec["release"]-(w["teacher"]-ref["teacher"])/cap["teacher"])<eps
                if rec["accepted"]:
                    assert rec["native"]<=0.
                    if arm!="fixed":
                        assert min(w["new"],w["teacher"])>=0.
                else:
                    assert obs==d["arms"][rec["fallback"]]
                if rec["changed"]==0:
                    assert obs==d["arms"][reference]
                if rec["changed_parent"]==0:
                    assert obs==d["arms"]["exchange"]
                if arm in arms[7:] and arm!="free":
                    assert w["teacher"]>=ref["teacher"]
                if arm in ("repair","split_repair","integer_repair"):
                    assert w["repair"]>=ref["repair"]
                if arm=="split_repair":
                    assert all(w[k]>=ref[k] for k in ("repairL","repairR"))
                if arm=="full_new":
                    assert w["new"]>=ref["new"]
                if proof and not proof["degenerate"]:
                    assert rec["objective"]<=proof["upper"]+eps
                    if rec["accepted"]:
                        assert abs(rec["objective"]-proof["lower"])<eps
                solvers.append(dict(**tag,arm=arm,accepted=rec["accepted"],fallback=rec["fallback"],
                    planes=p["planes"],changed_pool=rec["changed"],changed_parent=rec["changed_parent"],
                    released=rec["release"],restored=rec["restore"],numeric_error=rec["numeric_error"],
                    teacher=w["teacher"],reference=ref["teacher"],retained=w["teacher"]/ref["teacher"],
                    missed=a+b,repair=w["repair"],pool_repair=ref["repair"],exchange_repair=alt["repair"],
                    repair_L=w["repairL"],repair_R=w["repairR"],objective=rec["objective"],
                    gap=proof["upper"]-rec["objective"] if "upper" in proof else None,
                    **{k:proof.get(k) for k in ("lower","upper","partial","overflow","source","seconds","degenerate")}))
            extra=dict(teacher=w["teacher"],teacher_unit=w["teacher"]/cap["teacher"],
                       new_unit=w["new"]/cap["new"],memo_unit=w["memory"]/(cap["memory"] or 1.),
                       cross_robust=rec["robust"] if rec else 0.,risk_repair=w["repair"],
                       old_linear=diag["old_linear"][arm],old_ce_gain=origin["old_ce"]-s["old_ce"],
                       objective=rec["objective"] if rec else 0.,**signals)
            assert all(math.isfinite(x) for x in extra.values())
            rows.append(dict(**tag,arm=arm,**s,**extra,**{"delta_"+k:s[k]-origin[k] for k in prior["metrics"]}))
    return rows,solvers,resources


def groups(rows):
    yield "all",rows
    for cohort in cfg["cohorts"]:
        part=[r for r in rows if r["cohort"]==cohort]
        yield cohort,part
        for model in cfg["settings"]:
            yield cohort+"_"+model,[r for r in part if r["kind"]==model]
    for model in cfg["settings"]:
        yield model,[r for r in rows if r["kind"]==model]
    for order,_ in cfg["pairs"]:
        yield str(order),[r for r in rows if r["order"]==order]


def run():
    rows,solvers,resources=individual()
    summary,contrasts,order_out=[],[],[]
    for group,block in groups(rows):
        main={r["i"]:r for r in block if r["arm"]==primary}
        for arm in arms:
            subset=[r for r in block if r["arm"]==arm]
            assert len(subset)==len(main)
            summary.append(dict(group=group,arm=arm,n=len(subset),**prior["summarize"](subset)))
            if arm==primary:
                continue
            diff={}
            for k in fields:
                vals=[main[r["i"]][k]-r[k] for r in subset]
                diff[k]=mean(vals)
                diff[k+"_up"]=sum(v>eps for v in vals)
                diff[k+"_down"]=sum(v< -eps for v in vals)
            assert abs(diff["new_cross_won"]-diff["new_cross_lost"]-diff["new_cross"])<eps
            contrasts.append(dict(group=group,against=arm,n=len(subset),**diff))
            if group=="all":
                for omitted,_ in cfg["pairs"]:
                    use=[r for r in subset if r["order"]!=omitted]
                    assert len(use)==15
                    order_out.append(dict(against=arm,omitted=omitted,**{
                        k:mean(main[r["i"]][k]-r[k] for r in use) for k in fields}))
    means={(r["group"],r["arm"]):r for r in summary}
    verdict={}
    for cohort,orders in cfg["cohorts"].items():
        models={m:means[cohort+"_"+m,primary]["delta_avg"] for m in cfg["settings"]}
        scores={o:means[str(o),primary]["delta_avg"] for o in orders}
        avg=means[cohort,primary]["delta_avg"]
        gate_ok=(avg>eps and sum(v>eps for v in models.values())>=gate["positive_models"]
                 and sum(v>eps for v in scores.values())>=gate["positive_orders"])
        base={r["against"]:r for r in contrasts if r["group"]==cohort}
        p,x=base[reference],base[parent]
        sl=[r for r in solvers if r["cohort"]==cohort and r["arm"]==primary]
        assert len(sl)==9
        verdict[cohort]=dict(delta_avg=avg,models=models,orders=scores,exploration_pass=gate_ok,
            preserved_both=sum(r["retained"]>=1 and r["repair"]>=r["pool_repair"] for r in sl),
            changed_exchange=sum(r["changed_parent"]>0 for r in sl),
            changed_pool=sum(r["changed_pool"]>0 for r in sl),no_mistakes=sum(r["missed"]==0 for r in sl),
            fallbacks=sum(not r["accepted"] for r in sl),
            **{"corrections_vs_"+parent:x["new_cross_won"],"reversals_vs_"+parent:x["new_cross_lost"],
               "old_vs_"+parent:x["old"],"new_cross_vs_"+parent:x["new_cross"]},
            recovery_transfer=x["new_cross_won"]>eps and x["new_cross"]>eps and x["old"]>=-eps,
            old_vs_pool=p["old"],new_cross_vs_pool=p["new_cross"],
            desired_tradeoff=p["old"]>=-eps and p["new_cross"]>eps)
    for k,v in (("paired",rows),("solver",solvers),("resources",resources),("summary",summary),
                ("contrasts",contrasts),("leave_order_out",order_out)):
        save(k,v)
    (out/"decision.json").write_text(json.dumps(verdict,indent=2,allow_nan=False)+"\n")
    for cohort,record in verdict.items():
        print(cohort,record)
    return rows,solvers


if __name__=="__main__":
    run()
