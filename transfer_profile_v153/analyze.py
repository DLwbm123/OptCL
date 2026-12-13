"""Recompute v153 paired outcomes, transfer and response-distance checks."""
import csv
import json
from pathlib import Path
import math
from statistics import mean

here = Path(__file__).resolve().parent
cfg = json.loads((here/"lock.json").read_text())
out = here/"results"
gate = cfg["gate"]
eps = gate["eps"]


def write(name,rows):
    with (out/(name+".csv")).open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(obs,base):
    v = {}
    for group,s in obs["scores"].items():
        n = s["n"]
        start = base["scores"][group]
        assert n==start["n"] and 0<=s["correct"]<=s["restricted"]<=s["within"]<=n
        assert s["correct"]-start["correct"]==s["won"]-s["lost"]
        v[group] = 100*s["correct"]/n
        for key in ("within","restricted","other","outside","won","lost"):
            v[group+"_"+key] = 100*s[key]/n
        v[group+"_cross"] = v[group+"_within"]-v[group+"_restricted"]
        v[group+"_rest"] = v[group+"_restricted"]-v[group]
        v[group+"_ce"] = s["ce"]
    v["avg"] = (v["old"]+v["new"])/2
    r = obs["ranking"]
    for k in ("auc","common","baseline_common","both","eligible"):
        v[k] = r[k]
    assert r["n_old"]>0 and r["n_new"]>0
    for k in ("old","new"):
        s = obs["readouts"][k]
        assert abs(s["actual"]-v[k])<eps
        for key in ("placebo","centered","change"):
            v[k+"_"+key] = s[key]
    v["bias"] = obs["bias"]
    assert all(math.isfinite(item) for item in v.values())
    return v


def run():
    pairs, actions, timing, info = [],[],[],[]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        p = json.loads((out/f"pair-{i:02d}.json").read_text())
        assert p["split"]=="development" and p["i"]==i
        assert p["kind"]==cfg["settings"][(i-1)%3]
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        assert p["steps"]==cfg["steps"]["language" if p["kind"]=="language" else "vision"]
        tag = {k:p[k] for k in ("i","kind","order","seed")}
        a,d = p["arms"], p["plan"]
        assert list(a)==cfg["arms"]
        assert d["root_error"]<cfg["root_tolerance"] and abs(d["at_root"]-.5)<1.e-5
        assert set(d["actions"])==set(cfg["arms"][4:])
        errors = []
        for arm,q in d["actions"].items():
            assert q["norm_error"]<1.e-5 and q["length"]>0
            report = dict(**tag,arm=arm,**q)
            if arm.startswith("eq_"):
                errors.append(abs(q["length"]/d["common"]-1))
                assert abs(q["target"]/d["common"]-1)<1.e-7
            else:
                assert q["accepted"]==(q["objective"]<=0 and q["native"]<=0)
                if not q["accepted"]:
                    assert a[arm]["scores"]==a["base"]["scores"]
            actions.append(report)
        timing.append(dict(**tag,peak_mib=p["peak_mib"],seconds=p["seconds"],
            **{k:d[k] for k in ("reference_seconds","signal_seconds","all_seconds")}))
        info.append(dict(**tag,common=d["common"],max_distance_error=max(errors),
            **{k:d[k] for k in ("intercept","root_error","at_zero","at_root")}))
        basic = scores(a["base"],a["base"])
        for arm,obs in a.items():
            v = scores(obs,a["base"])
            diff = {"delta_"+k:v[k]-basic[k] for k in ("old","new","avg","old_within","new_within",
                 "old_cross","new_cross","old_rest","new_rest","risk","check","old_ce","new_ce","auc","both")}
            diff["delta_common"] = v["common"]-v["baseline_common"]
            pairs.append(dict(**tag,arm=arm,**v,**diff))
    summary = []
    for group,names in (("all",["all"]),("kind",cfg["settings"]),("order",[p[0] for p in cfg["pairs"]])):
        for key in names:
            for arm in cfg["arms"]:
                r = [p for p in pairs if p["arm"]==arm and (group=="all" or key==p[group])]
                assert len(r)==(9 if group=="all" else 3)
                value = {k:mean(s[k] for s in r) for k in list(r[0])[5:]}
                counts = {k+"_wins":sum(s["delta_"+k]>eps for s in r)
                          for k in ("old","old_within","auc","common")}
                summary.append(dict(group=group,name=key,arm=arm,n=len(r),**value,**counts,
                    worst=min(s["delta_new"] for s in r),
                    unsafe=sum(s["delta_new"]<gate["worst_new"]-eps for s in r),
                    both_up=sum(s["delta_new"]>=-eps and s["delta_old"]>eps for s in r)))
    overview = {r["arm"]:r for r in summary if r["group"]=="all"}
    m,raw = overview["profile"],overview["raw"]
    models = [r for r in summary if r["group"]=="kind" and r["arm"]=="profile"]
    decisions = {}
    decisions["basic"] = dict(old=m["delta_old"]>=gate["old"]-eps,
        wins=m["old_wins"]>=gate["old_wins"],models=all(r["delta_old"]>eps for r in models),
        new=m["delta_new"]>=gate["mean_new"]-eps,worst=m["unsafe"]==0)
    decisions["retention"] = dict(available=raw["delta_old"]>eps,
        old=m["old"]-raw["old"]>=gate["retain"]-eps,new=m["new"]-raw["new"]>=gate["improve"]-eps)
    decisions["discrimination"] = dict(within=m["delta_old_within"]>eps,
        wins=m["old_within_wins"]>=gate["old_within_wins"],
        models=all(r["delta_old_within"]>=-eps for r in models),
        retain=m["old_within"]-raw["old_within"]>=gate["retain"]-eps,
        auc=m["delta_auc"]>eps and m["auc_wins"]>=gate["transfer_wins"],
        common=m["delta_common"]>eps and m["common_wins"]>=gate["transfer_wins"])
    decisions["controls"] = {k:m["avg"]>overview[k]["avg"]+eps
                             for k in ("fixed","inside","teacher","current","mean","joint")}
    decisions["matched"] = dict(
        valid=all(r["accepted"] for r in actions if r["arm"] in ("fixed","inside","profile")),
        distance=max(r["max_distance_error"] for r in info)<=.001,
        fixed=overview["eq_profile"]["avg"]>overview["eq_fixed"]["avg"]+eps,
        inside=overview["eq_profile"]["avg"]>overview["eq_inside"]["avg"]+eps,
        transfer=m["check_lost"]<raw["check_lost"]-eps)
    result = dict(**decisions,expand=all(all(r.values()) for r in decisions.values()))
    for name,records in (("paired",pairs),("summary",summary),("actions",actions),("timing",timing),("roots",info)):
        write(name,records)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    run()
