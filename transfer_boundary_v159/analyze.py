"""Reconstruct every paired readout and enforce the declared panel separation checks."""
import csv
import json
import math
from pathlib import Path
import runpy
from statistics import mean

root=Path(globals().get("experiment_root",Path(__file__).resolve().parent))
out=root/"results"
prior=runpy.run_path(str(root.parent/"transfer_consensus_v157/analyze.py"))
cfg=json.loads((root/"lock.json").read_text())
arms=cfg["arms"]
gate=cfg["gate"]
eps=gate["eps"]
main,parent,pool=[gate[k] for k in ("primary","reference","second_reference")]
new_arms=arms[cfg["source_arms"]:]
detailed=["base",pool,parent,*new_arms]
panels=("risk","check","new")
acc=("old","new","avg","old_cross","old_within","new_within","new_cross","new_vs_old",
     "new_won","new_lost","new_in_only","new_out_only","new_both","check","check_lost","check_won",
     "risk","risk_lost","risk_won","check_cross","risk_cross","old_ce","new_ce","old_linear",
     "teacher_gain","recovery_gain","new_gain","norm","native")
signed=cfg.get("signed",False)
screened={v:k for k,v in cfg["boundary"].get("screen",{"net":"protected"}).items()}
joint=cfg["boundary"].get("joint",{})
risks=("within_only","cross_only","boundary")+(("tight","credit","net") if signed else ())
bounds=tuple(k+"_"+metric for k in panels for metric in risks)
fields=acc+bounds


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(rows):
    yield "all",rows
    for cohort in cfg["cohorts"]:
        sub=[r for r in rows if r["cohort"]==cohort]
        yield cohort,sub
        for m in cfg["settings"]:
            yield cohort+"_"+m,[r for r in sub if r["kind"]==m]
    for m in cfg["settings"]:
        yield m,[r for r in rows if r["kind"]==m]
    for o,_ in cfg["pairs"]:
        yield str(o),[r for r in rows if r["order"]==o]


def check_panel(d,name,key,stat):
    raw=d["arms"][name][key]
    n=raw["n"]
    assert all(stat[k]==raw[k] for k in ("n","correct","won","lost","both"))
    assert stat["inside"]==raw["in_only"]+raw["both"]
    assert stat["outside"]==raw["out_only"]+raw["both"]
    assert stat["boundary"]+eps>=raw["lost"]/n
    assert all(0.<=stat[k]<=2. for k in risks[:3])
    assert stat["boundary"]+eps>=max(stat[k] for k in risks[:2])
    if signed:
        assert stat["tight"]<=stat["boundary"]+eps and stat["tight"]+eps>=raw["lost"]/n
        assert 0.<=stat["credit"]<=raw["won"]/n+eps
        assert abs(stat["tight"]-stat["credit"]-stat["net"])<eps
        assert stat["net"]+eps>=(raw["lost"]-raw["won"])/n


def individual():
    pairs,finite,trials,resources=[],[],[],[]
    n=len(cfg["pairs"])*len(cfg["settings"])
    assert len(list(out.glob("pair-??.json")))==n
    assert sorted(i for lane in cfg["lanes"] for i in lane)==list(range(1,n+1))
    for i in range(1,n+1):
        d=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert d["i"]==i and d["split"]=="development" and set(d["arms"])==set(arms)
        assert [d["order"],d["seed"]]==cfg["pairs"][(i-1)//3]
        assert d["kind"]==cfg["settings"][(i-1)%3]
        assert d["steps"]==cfg["steps"]["language" if d["kind"]=="language" else "vision"]
        cohort,=[k for k,v in cfg["cohorts"].items() if d["order"] in v]
        tag=dict(cohort=cohort,**{k:d[k] for k in ("i","kind","order","seed")})
        diag,plan=d["diagnostics"],d["plan"]
        m=plan["finite"]
        rec=plan["records"]
        ref=rec[pool]["written"]
        h=rec[parent]["written"]
        assert ref["teacher"]>0.
        base=d["arms"]["base"]
        origin=prior["score"](base,base,d["kind"])
        assert sum(plan["missed"].values())==base["risk"]["n"]-base["risk"]["cross"]
        assert bool(plan["common_width"])==(d["kind"]=="language")
        resources.append(dict(**tag,**plan["memory"],a_width=plan["common_width"],planes=plan["planes"],
             extra_seconds=m["seconds"],gradient_seconds=m["gradient_seconds"],
             **{k:v for k,v in d.items() if k.endswith("seconds") or k=="peak_mib"}))
        for arm in arms:
            obs=d["arms"][arm]
            s=prior["score"](obs,base,d["kind"])
            r=rec.get(arm)
            w=r["written"] if r else {k:0. for k in ref}
            if arm in new_arms+[parent]:
                assert w["teacher"]>=ref["teacher"] and w["repair"]>=ref["repair"]
                assert w["new"]>=min(ref["new"],h["new"])
                assert r["norm_error"]<1.e-5
                if r["accepted"]:
                    assert r["native"]<=0.
            treatment=arm in new_arms
            act=m["selected"][arm] if treatment else {}
            if treatment and act["changed"]==0:
                assert obs==d["arms"][parent]
            if treatment:
                assert act["relative_l2"]<=act["radius"]+eps
            add=dict(teacher_gain=w["teacher"],recovery_gain=w["repair"],new_gain=w["new"],
                     retention=w["teacher"]/ref["teacher"],old_linear=diag["old_linear"][arm],
                     norm=r["written_norm"] if r else 0.,native=r["native"] if r else 0.,
                     changed=act.get("changed",0),relative_l2=act.get("relative_l2",0.),
                     radius=act.get("radius",0.))
            row=dict(**tag,arm=arm,**s,**add,**{"delta_"+k:s[k]-origin[k] for k in prior["metrics"]})
            assert all(math.isfinite(x) for x in add.values())
            pairs.append(row)
            if arm not in detailed:
                continue
            ext={}
            for key in panels:
                if key=="risk":
                    if arm=="base":
                        ext.update({key+"_"+k:0. for k in risks})
                        continue
                    if treatment:
                        stat=act["stats"]
                        if arm!="predicted":
                            center=m["parent"]
                            assert stat["lost"]<=center["lost"] and stat["correct"]>=center["correct"]
                            term=screened.get(arm,arm)
                            assert stat[term]<=center[term]
                            if arm in screened or arm in joint:
                                assert stat["teacher_ce"]<=center["teacher_ce"]
                    else:
                        stat=m["parent" if arm==parent else "pool"]
                else:
                    stat=diag["supplement"][key][arm]
                check_panel(d,arm,key,stat)
                ext.update({key+"_"+k:100*stat[k] for k in risks})
            finite.append(dict(**{k:row[k] for k in [*tag,"arm",*acc]},**ext))
        for term,records in m["trials"].items():
            for call in records:
                p=call["proof"]
                stat=call["stats"] or {}
                assert p["lower"]<=p["upper"]+eps
                trials.append(dict(**tag,term=term,radius=call["radius"],feasible=call["feasible"],
                    finite_pass=call["accepted"],changed=call["changed"],predicted=p["predicted"],
                    actual=m["parent"][term]-stat[term] if stat else None,
                    gap=p["upper"]-p["lower"],partial=p["partial"],overflow=p["overflow"],
                    source=p["source"],solve_seconds=call["solve_seconds"],seconds=call["seconds"],
                    lower=p["lower"],upper=p["upper"],integer_calls=len(p["attempts"])))
    return pairs,finite,trials,resources


def run():
    pairs,finite,trials,resources=individual()
    summary,tables,contrasts,leave=[],[],[],[]
    for group,block in groups(pairs):
        for arm in arms:
            sub=[r for r in block if r["arm"]==arm]
            summary.append(dict(group=group,arm=arm,n=len(sub),**prior["summarize"](sub),
                moved=sum(r["changed"]>0 for r in sub)))
    for group,block in groups(finite):
        selected={r["i"]:r for r in block if r["arm"]==main}
        for arm in detailed:
            sub=[r for r in block if r["arm"]==arm]
            assert len(sub)==len(selected)
            tables.append(dict(group=group,arm=arm,n=len(sub),**{k:mean(r[k] for r in sub) for k in fields}))
            if arm==main:
                continue
            delta={}
            for k in fields:
                vals=[selected[r["i"]][k]-r[k] for r in sub]
                delta[k]=mean(vals)
                delta[k+"_up"]=sum(v>eps for v in vals)
                delta[k+"_down"]=sum(v< -eps for v in vals)
            for key in panels:
                assert abs(delta[key]-delta[key+"_won"]+delta[key+"_lost"])<eps
            contrasts.append(dict(group=group,against=arm,n=len(sub),**delta))
            if group=="all":
                for omitted,_ in cfg["pairs"]:
                    rem=[r for r in sub if r["order"]!=omitted]
                    leave.append(dict(against=arm,omitted=omitted,**{
                        k:mean(selected[r["i"]][k]-r[k] for r in rem) for k in fields}))
    results={(r["group"],r["arm"]):r for r in summary}
    decision={}
    for cohort,orders in cfg["cohorts"].items():
        models={m:results[cohort+"_"+m,main]["delta_avg"] for m in cfg["settings"]}
        scores={o:results[str(o),main]["delta_avg"] for o in orders}
        avg=results[cohort,main]["delta_avg"]
        passed=(avg>eps and sum(v>eps for v in models.values())>=gate["positive_models"]
                  and sum(v>eps for v in scores.values())>=gate["positive_orders"])
        diffs={r["against"]:r for r in contrasts if r["group"]==cohort}
        h,p=diffs[parent],diffs[pool]
        decision[cohort]=dict(delta_avg=avg,models=models,orders=scores,exploration_pass=passed,
            changed=results[cohort,main]["moved"],old_vs_H=h["old"],new_vs_H=h["new"],
            new_lost_vs_H=h["new_lost"],new_won_vs_H=h["new_won"],new_bound_vs_H=h["new_boundary"],
            check_vs_H=h["check"],check_lost_vs_H=h["check_lost"],
            check_bound_vs_H=h["check_boundary"],old_vs_P=p["old"],new_vs_P=p["new"],
            tradeoff=h["old"]>=-eps and h["new"]>eps)
        if signed:
            decision[cohort].update({k+"_vs_H":h[k] for k in bounds
                                     if k.endswith(("_tight","_credit","_net"))})
    for name,data in (("paired",pairs),("finite",finite),("trials",trials),("resources",resources),
            ("summary",summary),("bounds",tables),("contrasts",contrasts),("leave_order_out",leave)):
        save(name,data)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    for k,d in decision.items():
        print(k,d)


if __name__=="__main__":
    run()
