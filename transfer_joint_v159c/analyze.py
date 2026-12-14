"""Recompute controls, actual H transitions and common gains without reading any model."""
from pathlib import Path
import csv
import runpy
import json
from statistics import mean

root=Path(globals().get("experiment_root",Path(__file__).resolve().parent))
prev=root.parent/"transfer_boundary_v159"
reader=runpy.run_path(str(prev/"analyze.py"),init_globals=dict(experiment_root=root))
save,cfg,out=reader["save"],reader["cfg"],reader["out"]
eps=cfg["gate"]["eps"]
panels=reader["panels"]
settings=cfg["boundary"]
targets=reader["detailed"]
h="integer_repair"
screens=reader["screened"]
joint=settings["joint"]


def table(name):
    with (out/(name+".csv")).open() as fp:
        return list(csv.DictReader(fp))


def extract():
    measured=[]
    choices=[]
    direct=("coupled","independent","h_lost","h_won","active_misses")
    idx={(int(r["i"]),r["arm"]):r for r in table("finite")}
    for i in range(1,1+len(cfg["pairs"])*len(cfg["settings"])):
        d=json.loads((out/f"pair-{i:02d}.json").read_text())
        m=d["plan"]["finite"]
        summary=d["diagnostics"]["supplement"]
        parent=m["parent"]
        pick=m["selected"]
        assert m["directions"]["n"]==parent["n"]
        tag=dict(i=i,cohort=idx[i,h]["cohort"],kind=d["kind"],order=d["order"],seed=d["seed"])
        source={"base":m["unrotated"],"pool":m["pool"],h:parent}
        source.update({k:v["stats"] for k,v in pick.items()})
        assert set(source)==set(targets)
        for name in targets:
            r=idx[i,name]
            q=source[name]
            gain=parent["teacher_ce"]-q["teacher_ce"]
            changed=int(pick[name]["changed"]>0) if name in pick else 0
            if name in screens or name in joint:
                assert gain>=0.
                key=screens.get(name,name)
                if changed:
                    assert any(v["accepted"] and v["stats"]==q and v["radius"]==pick[name]["radius"]
                               for v in m["trials"][key])
                if name in screens and source[key]["teacher_ce"]<=parent["teacher_ce"]:
                    assert pick[key]==pick[name]
            x=dict(**tag,arm=name,moved=changed,teacher_gain=gain,teacher_pass=int(gain>=0.),
                   old_ce_gain=float(idx[i,h]["old_ce"])-float(r["old_ce"]))
            for col in ("old","new","avg","risk","check","new_lost","new_won","new_within","new_cross"):
                x[col]=float(r[col])-float(idx[i,h][col])
            for key in panels:
                scores=source if key=="risk" else summary[key]
                stat=scores[name]
                raw=d["arms"][name][key]
                assert all(stat[t]==raw[t] for t in ("n","correct","won","lost"))
                for t in direct:
                    assert -eps<=stat[t]<=1.+eps
                    x[key+"_"+t]=100.*stat[t]
                error=1.-stat["correct"]/stat["n"]
                assert error<=2.*min(stat["coupled"],stat["independent"])+eps
                assert error<=stat["coupled"]+.5*stat["active_misses"]+eps
                x[key+"_coupled_gain"]=100.*(scores[h]["coupled"]-stat["coupled"])
                x[key+"_independent_gain"]=100.*(scores[h]["independent"]-stat["independent"])
                assert abs(x[key]-100.*(stat["h_won"]-stat["h_lost"]))<eps
                for k in ("h_lost","h_won"):
                    count=stat[k]*stat["n"]
                    assert abs(count-round(count))<eps
                if name==h:
                    assert stat["h_lost"]==stat["h_won"]==0.
                if name=="joint" and key=="risk":
                    assert x[key+"_coupled_gain"]>=-eps
            measured.append(x)
        for term,records in m["trials"].items():
            assert [r["radius"] for r in records]==settings["radii"]
            if term not in joint:
                continue
            for r in records:
                p,s=r["proof"],r["stats"]
                if s is None:
                    assert not r["feasible"] and not r["accepted"]
                a=parent[term]-s[term] if s else None
                b=parent["teacher_ce"]-s["teacher_ce"] if s else None
                changed=int(r["changed"]>0)
                both=int(s is not None and a>=0 and b>=0)
                counts=int(s is not None and s["correct"]>=parent["correct"] and s["lost"]<=parent["lost"])
                assert bool(r["accepted"])==bool(both and counts)
                assert min(p["predicted_new"],p["predicted_teacher"])>=-eps
                if min(p["scale_new"],p["scale_teacher"])>0:
                    v=min(p["predicted_new"]/p["scale_new"],p["predicted_teacher"]/p["scale_teacher"])
                    assert abs(p["predicted"]-v)<eps and p["lower"]-eps<=v<=p["upper"]+eps
                choices.append(dict(**tag,arm=term,radius=r["radius"],moved=changed,
                    valid=int(r["feasible"]),positive=int(p["predicted"]>eps),
                    new_prediction=p["predicted_new"],teacher_prediction=p["predicted_teacher"],
                    common_gain=p["predicted"],new_scale=p["scale_new"],teacher_scale=p["scale_teacher"],
                    actual_new=a,actual_teacher=b,both=both,counts=counts,accepted=int(r["accepted"]),
                    gap=p["upper"]-p["lower"]))
    save("transitions",measured)
    save("common",choices)
    return measured,choices


def summarize(measured,choices):
    summary=[]
    differences=[]
    labels=[("joint",h),("joint","guard_coupled"),("joint","coupled"),("joint","joint_ce"),
            ("joint","joint_net"),("joint","joint_independent"),("joint","cross_entropy"),
            ("joint_ce","guard_ce"),("joint_net","protected"),("guard_coupled","coupled")]
    if reader["main"]=="joint_net":
        labels=[("joint_net",name) for name in targets if name!="joint_net"]
    fields=list(measured[0])[6:]
    for group,block in reader["groups"](measured):
        idx={(r["i"],r["arm"]):r for r in block}
        def describe(rows,arm,reference=None):
            result=dict(group=group,arm=arm,n=len(rows))
            if reference:
                result.update(reference=reference)
            for col in fields:
                values=[r[col]-(idx[r["i"],reference][col] if reference else 0.) for r in rows]
                result[col]=mean(values)
                result[col+"_up"]=sum(v>eps for v in values)
                result[col+"_down"]=sum(v< -eps for v in values)
            return result
        for name in targets:
            summary.append(describe([r for r in block if r["arm"]==name],name))
        for name,ref in labels:
            differences.append(describe([r for r in block if r["arm"]==name],name,ref))
    save("outcomes",summary)
    save("differences",differences)
    count=[]
    for term in joint:
        r=[v for v in choices if v["arm"]==term]
        active=[v for v in r if v["moved"] and v["valid"]]
        count.append(dict(arm=term,n=len(r),positive=sum(v["positive"] for v in r),active=len(active),
            teacher_ok=sum(v["actual_teacher"]>=0 for v in active),
            new_ok=sum(v["actual_new"]>=0 for v in active),both=sum(v["both"] for v in active),
            counts=sum(v["counts"] for v in active),accepted=sum(v["accepted"] for v in active),
            gap=mean(v["gap"] for v in r)))
    save("candidate_counts",count)


def across():
    """Descriptive only. Each comparison uses all matching trajectories for that branch."""
    studies=(prev,root.parent/"transfer_signed_v159b",root)
    idx={}
    for study in studies:
        with (study/"results"/"finite.csv").open() as f:
            for r in csv.DictReader(f):
                tag=r["order"],r["kind"],r["arm"]
                assert tag not in idx
                idx[tag]=r
    assert len(set(r["order"] for r in idx.values()))==len(set(r["seed"] for r in idx.values()))==18
    stats=[]
    for name in ("pool",h,"boundary","cross_entropy","predicted","net","protected",
                 "joint","joint_net","joint_independent","joint_ce","guard_coupled"):
        for other in ("base",h,"cross_entropy"):
            if name==other:
                continue
            for kind in ("all",*cfg["settings"]):
                part=[r for r in idx.values() if r["arm"]==name and (kind=="all" or r["kind"]==kind)]
                orders=sorted(set(r["order"] for r in part))
                size=3 if kind=="all" else 1
                assert len(part)==size*len(orders)
                line=dict(arm=name,against=other,kind=kind,n=len(part),orders=len(orders))
                for k in ("old","new","avg","new_lost","new_won","new_within","new_cross",
                          "risk_boundary","check_boundary","new_boundary"):
                    by={order:[] for order in orders}
                    for r in part:
                        ref=idx[r["order"],r["kind"],other]
                        assert ref["seed"]==r["seed"]
                        by[r["order"]].append(float(r[k])-float(ref[k]))
                    assert all(len(b)==size for b in by.values())
                    full=[v for b in by.values() for v in b]
                    loo=[mean(mean(b) for order,b in by.items() if order!=drop) for drop in orders]
                    line.update({k:mean(full),k+"_up":sum(v>eps for v in full),
                                 k+"_down":sum(v< -eps for v in full),
                                 k+"_loo_min":min(loo),k+"_loo_max":max(loo)})
                assert abs(line["new"]-line["new_won"]+line["new_lost"])<eps
                stats.append(line)
    save("across",stats)


if __name__=="__main__":
    reader["run"]()
    runpy.run_path(str(prev/"audit.py"))["run"](root)
    summarize(*extract())
    across()
