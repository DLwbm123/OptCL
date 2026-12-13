"""Same-endpoint test of the effect of rounding on both constrained directions."""
from pathlib import Path
import json
import runpy
from statistics import mean

root=Path(__file__).resolve().parent
prev=root.parent/"transfer_recovery_v158b"
reader=runpy.run_path(str(prev/"analyze.py"),init_globals=dict(experiment_root=root))
out,cfg,save=reader["out"],reader["cfg"],reader["save"]
primary=cfg["gate"]["primary"]
refine=cfg["solver"]["refine"]
eps=cfg["gate"]["eps"]
metrics=("objective","old","new","avg","new_cross_won","new_cross_lost","new_cross",
         "new_within","check_cross","risk_repair","check_repair","new_repair","old_linear","old_ce_gain")


def run():
    pairs,solvers=reader["run"]()
    index={(r["i"],r["arm"]):r for r in pairs}
    ss={(r["i"],r["arm"]):r for r in solvers}
    paired=[]
    for i in range(1,19):
        plan=json.loads((out/f"pair-{i:02d}.json").read_text())["plan"]
        for name,old in refine.items():
            r,s=ss[i,name],ss[i,old]
            p,q=plan["bounds"][name],plan["bounds"][old]
            assert not p["degenerate"] and not q["degenerate"]
            assert abs(p["upper"]-q["upper"])<eps
            assert p["pre_objective"]>=s["objective"]-eps
            assert r["gap"]<=s["gap"]+eps and r["gap"]>=-eps
            assert r["retained"]>=1.
            if name==primary:
                assert r["repair"]>=r["pool_repair"]
            tag={k:r[k] for k in ("i","kind","cohort","order","seed")}
            tries=p["attempts"]
            m=index[i,name]
            a=index[i,old]
            effects={k:m[k]-a[k] for k in metrics}
            assert abs(s["gap"]-r["gap"]-effects["objective"])<eps
            assert abs(effects["new_cross_won"]-effects["new_cross_lost"]-effects["new_cross"])<eps
            paired.append(dict(**tag,arm=name,reference=old,previous_gap=s["gap"],gap=r["gap"],
                previous_pool=int(s["changed_pool"]==0),same_pool=int(r["changed_pool"]==0),
                retained=r["retained"],time_before=q["seconds"],time_after=p["seconds"],
                attempts=len(tries),solves_with_incumbent=sum(v["feasible"] for v in tries),
                non_optimal_status=sum(v["status"]!=0 for v in tries),
                improved=int(effects["objective"]>eps),**effects))
    save("rounding",paired)
    table=[]
    for group,block in reader["groups"](paired):
        for arm in refine:
            sub=[r for r in block if r["arm"]==arm]
            avg={k:mean(r[k] for r in sub) for k in ("previous_gap","gap","time_before","time_after",*metrics)}
            counts={k:sum(r[k] for r in sub) for k in ("previous_pool","same_pool","attempts","solves_with_incumbent",
                    "non_optimal_status","improved")}
            table.append(dict(group=group,arm=arm,n=len(sub),**avg,**counts,
                max_gap=max(r["gap"] for r in sub),min_retained=min(r["retained"] for r in sub)))
    save("rounding_summary",table)
    decisions=json.loads((out/"decision.json").read_text())
    for cohort,orders in cfg["cohorts"].items():
        for name in refine:
            sub=[r for r in pairs if r["cohort"]==cohort and r["arm"]==name]
            assert len(sub)==9
            def by(key,group):
                return [mean(r["delta_avg"] for r in sub if r[key]==k) for k in group]
            model=by("kind",cfg["settings"])
            order=by("order",orders)
            passed=mean(model)>eps and sum(v>eps for v in model)>=2 and sum(v>eps for v in order)>=2
            vs_p={k:mean(r[k]-index[r["i"],"pool"][k] for r in sub) for k in ("old","new_cross")}
            if name==primary:
                assert decisions[cohort]["exploration_pass"]==passed
            decisions[cohort][name]=dict(delta_avg=mean(model),models=model,orders=order,
                exploration_pass=passed,old_vs_pool=vs_p["old"],new_cross_vs_pool=vs_p["new_cross"],
                desired_tradeoff=vs_p["old"]>=-eps and vs_p["new_cross"]>eps)
    (out/"decision.json").write_text(json.dumps(decisions,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
