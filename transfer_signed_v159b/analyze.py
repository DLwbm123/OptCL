"""Net-error bounds, teacher drift and two-study replication. No model access needed."""
from pathlib import Path
import json
import csv
import runpy
from statistics import mean

root=Path(__file__).resolve().parent
prev=root.parent/"transfer_boundary_v159"
reader=runpy.run_path(str(prev/"analyze.py"),init_globals=dict(experiment_root=root))
cfg,save,out=reader["cfg"],reader["save"],reader["out"]
eps=cfg["gate"]["eps"]
targets=("integer_repair","predicted","within_only","cross_only","cross_entropy","energy",
         "boundary","tight","net","protected")
different=("old","new","avg","new_lost","new_won","new_boundary","new_tight","new_credit","new_net",
           "check","check_lost","check_won","check_net","risk","risk_net","new_within","new_cross")


def table(name,folder=root):
    with (folder/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def teacher_scores(idx):
    records=[]
    for j in range(1,19):
        d=json.loads((out/f"pair-{j:02d}.json").read_text())
        f=d["plan"]["finite"]
        offered=f["selected"]
        i=str(j)
        h=idx[i,"integer_repair"]
        for name in targets:
            s=idx[i,name]
            state=f["parent"] if name=="integer_repair" else offered[name]["stats"]
            teacher_delta=f["parent"]["teacher_ce"]-state["teacher_ce"]
            if name=="protected":
                assert teacher_delta>=0.
                # A teacher check cannot change an already eligible net winner.
                if offered["net"]["stats"]["teacher_ce"]<=f["parent"]["teacher_ce"]:
                    assert offered["net"]==offered["protected"]
                if offered[name]["changed"]:
                    assert any(t["accepted"] and t["stats"]==state and
                               t["radius"]==offered[name]["radius"] for t in f["trials"]["net"])
            vals={k:float(s[k])-float(h[k]) for k in ("old","new","avg","old_linear","new_lost","new_won","new_net")}
            records.append(dict(**{k:s[k] for k in ("i","order","seed","kind","arm","cohort")},**vals,
                teacher_ce_gain=teacher_delta,old_ce_gain=float(h["old_ce"])-float(s["old_ce"]),
                moved=int(bool(offered.get(name,{}).get("changed",0))),
                passed_teacher=int(teacher_delta>=0.)))
    save("teacher",records)
    return records


def signed_checks():
    finite=table("finite")
    idx={(r["i"],r["arm"]):r for r in finite}
    teachers=teacher_scores(idx)
    teacher={(r["i"],r["arm"]):r for r in teachers}
    slack=[]
    for arm in targets:
        for panel in ("risk","check","new"):
            part=[r for r in finite if r["arm"]==arm]
            def avg(k):
                return mean(float(r[panel+"_"+k]) for r in part)
            q,u,c,n,l,w=[avg(k) for k in ("boundary","tight","credit","net","lost","won")]
            assert abs(n-u+c)<eps and n+eps>=l-w
            assert abs(avg("won")-avg("lost")-mean(float(r[panel])-float(idx[r["i"],"base"][panel])
                                                  for r in part))<eps
            slack.append(dict(arm=arm,panel=panel,broad=q,tight=u,credit=c,net=n,lost=l,won=w,
                        error_increase=l-w,safe_discount=q-u,reversal_slack=u-l,
                        remaining_credit=w-c,net_slack=n-l+w))
    save("slack",slack)
    report=[]
    comparisons=[("tight","boundary"),("net","tight"),("net","boundary"),("protected","net"),
                 ("protected","integer_repair"),("net","integer_repair"),("net","cross_entropy")]
    for group,block in reader["groups"]([{**r,"order":int(r["order"])} for r in finite]):
        for arm,ref in comparisons:
            part=[r for r in block if r["arm"]==arm]
            outrow=dict(group=group,arm=arm,reference=ref,n=len(part))
            for k in (*different,"teacher_ce_gain","old_ce_gain"):
                values=[]
                for r in part:
                    lookup=teacher if k in ("teacher_ce_gain","old_ce_gain") else idx
                    values.append(float(lookup[r["i"],arm][k])-float(lookup[r["i"],ref][k]))
                outrow[k]=mean(values)
                outrow[k+"_up"]=sum(v>eps for v in values)
                outrow[k+"_down"]=sum(v< -eps for v in values)
            report.append(outrow)
    save("increments",report)


def replicate():
    paired=[]
    for label,folder in (("first_study",prev),("second_study",root)):
        observed=table("finite",folder)
        idx={(r["i"],r["arm"]):r for r in observed}
        for r in observed:
            if r["arm"]!="boundary":
                continue
            for ref in ("base","integer_repair","pool","cross_entropy","within_only","predicted"):
                b=idx[r["i"],ref]
                assert r["order"]==b["order"] and r["seed"]==b["seed"]
                paired.append(dict(study=label,order=r["order"],seed=r["seed"],kind=r["kind"],against=ref,
                    **{k:float(r[k])-float(b[k]) for k in ("new","old","avg","new_lost","new_won",
                        "check","risk","risk_boundary","check_boundary","new_boundary","new_within","new_cross")}))
    assert len({r["order"] for r in paired})==len({r["seed"] for r in paired})==12
    rows=[]
    for study in ("all","first_study","second_study"):
        for kind in ("all",*cfg["settings"]):
            for reference in sorted({r["against"] for r in paired}):
                sub=[r for r in paired if r["against"]==reference and (kind=="all" or r["kind"]==kind)
                     and (study=="all" or r["study"]==study)]
                orders=sorted({r["order"] for r in sub})
                item=dict(study=study,kind=kind,against=reference,n=len(sub),orders=len(orders))
                for k in list(sub[0])[5:]:
                    group_means=[mean(r[k] for r in sub if r["order"]==o) for o in orders]
                    loo=[mean(group_means[:j]+group_means[j+1:]) for j in range(len(orders))]
                    item[k]=mean(group_means)
                    item[k+"_up"]=sum(r[k]>eps for r in sub)
                    item[k+"_down"]=sum(r[k]< -eps for r in sub)
                    item[k+"_loo_low"]=min(loo)
                    item[k+"_loo_high"]=max(loo)
                rows.append(item)
    save("replication",rows)


if __name__=="__main__":
    reader["run"]()
    runpy.run_path(str(prev/"audit.py"))["run"](root)
    signed_checks()
    replicate()
