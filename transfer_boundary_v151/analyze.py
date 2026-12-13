"""Rebuild paired tables and the predeclared decision using only aggregate records."""
from pathlib import Path
import csv
import json
import math
from statistics import mean

root = Path(__file__).resolve().parent
cfg = json.loads((root/"lock.json").read_text())
out = root/"results"
gate = cfg["gate"]
eps = gate["eps"]


def save(name,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(obs,base):
    values = {}
    for key in ("old","new","risk","check"):
        cur = obs[key]
        s = cur["boundary"]
        n = s["n"]
        assert n==cur["n"]==base[key]["n"]
        assert 0<=cur["correct"]<=cur["restricted"]<=cur["within"]<=n
        assert cur["lost"]==s["lost"] and cur["won"]==s["won"]
        assert cur["correct"]-base[key]["correct"]==cur["won"]-cur["lost"]
        assert s["baseline"]==base[key]["correct"] and s["baseline"]>0
        assert 0<=s["bad"]<=s["baseline"]
        values[key] = 100*cur["correct"]/n
        for feat in ("within","other","outside","restricted","lost","won"):
            values[key+"_"+feat] = 100*cur[feat]/n
        values[key+"_conditional_loss"] = 100*s["lost"]/s["baseline"]
        values[key+"_bad"] = 100*s["bad"]/n
        values[key+"_rms"] = s["rms"]
        values[key+"_ce"] = cur["ce"]
        values[key+"_cross"] = 100*(cur["within"]-cur["restricted"])/n
        values[key+"_rest"] = 100*(cur["restricted"]-cur["correct"])/n
        assert abs(values[key+"_within"]-values[key+"_cross"]-values[key+"_rest"]-values[key])<eps
    values["avg"] = (values["old"]+values["new"])/2
    assert all(math.isfinite(v) for v in values.values())
    return values


def run():
    assert len(list(out.glob("pair-??.json")))==9
    pairs, traces, filters, timing, events = [],[],[],[],[]
    for i in range(1,10):
        obj = json.loads((out/f"pair-{i:02d}.json").read_text())
        assert obj["i"]==i and obj["kind"]==cfg["settings"][(i-1)%3]
        assert [obj["order"],obj["seed"]]==cfg["pairs"][(i-1)//3]
        assert obj["split"]==cfg["split"]=="development"
        assert obj["steps"]==cfg["steps"]["language" if obj["kind"]=="language" else "vision"]
        tag = {k:obj[k] for k in ("i","kind","order","seed")}
        plan,arms = obj["plan"], obj["arms"]
        assert list(arms)==cfg["arms"]
        basic = scores(arms["base"],arms["base"])
        timing.append(dict(**tag,seconds=obj["seconds"],peak_mib=obj["peak_mib"],
            setup=plan["setup_seconds"],decision=plan["decision_seconds"],planes=plan["planes"],
            raw_valid=plan["raw_valid"],linear_valid=plan["linear_valid"],
            guard_valid=plan["guard3"]["valid"],partial_valid=plan["guard2"]["valid"],
            **{k+"_seconds":plan[k]["seconds"] for k in ("mean","margin","joint")}))
        act = plan["actions"]
        assert abs(act["matched"]["target"]-act["joint"]["target"])<eps
        assert abs(act["matched"]["relative"]-act["joint"]["relative"])<2.e-5
        for k in ("guard2","guard3"):
            s = plan[k]
            assert not s["valid"] or max(s["error"],s["solver_error"])<=cfg["feasibility"]
            traces.append(dict(**tag,arm=k,index=0,**plan[k]))
        for arm,d in arms.items():
            vals = scores(d,arms["base"])
            diag = act[arm]
            assert diag["error"]<1.e-5 and diag["norm_error"]<1.e-5
            assert diag["native"]<=0 and diag["teacher"]<=0
            if arm in ("guard","matched","mean","joint"):
                assert diag["conditional"]<=0
            if not plan["different"][arm]:
                assert arms["joint"]==d
            pairs.append(dict(**tag,arm=arm,initial=obj["initial"]["seen"],**vals,
                **{"delta_"+k:vals[k]-basic[k] for k in vals}))
            for key,obs in d.items():
                events.append(dict(**tag,arm=arm,sample=key,**obs["boundary"]))
            f = dict(**tag,arm=arm,**diag,different_from_joint=plan["different"][arm])
            if arm in ("mean","margin","joint"):
                p = plan[arm]
                path = p["path"]
                chosen = path[p["selected"]]
                assert chosen["index"]==p["selected"] and len(path)<=cfg["cuts"]+1
                assert chosen["violation"]==min(r["violation"] for r in path if "violation" in r)
                actual = vals["risk_rms"] if arm!="mean" else max(0., vals["risk_ce"]-basic["risk_ce"])
                assert abs(chosen["violation"]-actual)<1.e-5, (i,arm,chosen["violation"],actual)
                for r in path:
                    s = r["solver"]
                    if s:
                        assert not s["valid"] or max(s["error"],s["solver_error"])<=cfg["feasibility"]
                    traces.append(dict(**tag,arm=arm,index=r["index"],selected=r["index"]==p["selected"],
                                  violation=r.get("violation"),distance=r.get("distance"),**(r["solver"] or {})))
                f.update(reason=p["stop"],rounds=len(path)-1,selected=p["selected"],
                    initial_violation=path[0]["violation"],final_violation=chosen["violation"])
            filters.append(f)

    summary = []
    for col,groups in (("all",["all"]),("kind",cfg["settings"]),("order",[p[0] for p in cfg["pairs"]])):
        for group in groups:
            for arm in cfg["arms"]:
                sub = [r for r in pairs if r["arm"]==arm and (col=="all" or r[col]==group)]
                assert len(sub)==(9 if col=="all" else 3)
                v = {k:mean(r[k] for r in sub) for k in list(sub[0])[5:]}
                summary.append(dict(group=col,name=group,arm=arm,n=len(sub),**v,
                    old_wins=sum(r["delta_old"]>eps for r in sub),
                    within_wins=sum(r["delta_old_within"]>eps for r in sub),
                    both=sum(r["delta_old"]>eps and r["delta_new"]>=-eps for r in sub),
                    unsafe=sum(r["delta_new"]<gate["worst_new"]-eps for r in sub),
                    worst=min(r["delta_new"] for r in sub)))
    overview = {r["arm"]:r for r in summary if r["group"]=="all"}
    models = [r for r in summary if r["group"]=="kind" and r["arm"]=="joint"]
    main,raw = overview["joint"],overview["raw"]
    ref = {(r["i"],r["arm"]):r for r in pairs}
    contrasts = []
    for arm in cfg["arms"][:-1]:
        for key in ("old","old_within","new","avg","risk_bad","check_bad","check_lost","new_lost"):
            values = [ref[i,"joint"][key]-ref[i,arm][key] for i in range(1,10)]
            contrasts.append(dict(reference=arm,metric=key,delta=mean(values),smallest=min(values),
                largest=max(values),positive=sum(v>eps for v in values),negative=sum(v< -eps for v in values)))
    parts = {}
    parts["performance"] = dict(old=main["delta_old"]>=gate["old"]-eps,
        wins=main["old_wins"]>=gate["old_wins"],models=all(r["delta_old"]>eps for r in models),
        new=main["delta_new"]>=gate["mean_new"]-eps, worst=main["unsafe"]==0,
        available=raw["delta_old"]>eps,retain=main["old"]-raw["old"]>=gate["retain"]-eps,
        improve=main["new"]-raw["new"]>=gate["improve"]-eps)
    parts["within"] = dict(up=main["delta_old_within"]>eps,
        wins=main["within_wins"]>=gate["old_within_wins"],
        models=all(r["delta_old_within"]>=-eps for r in models),
        retain=main["old_within"]-raw["old_within"]>=gate["retain"]-eps)
    parts["teacher"] = dict(inside=main["old_within"]>overview["margin"]["old_within"]+eps,
        old=main["old"]-overview["margin"]["old"]>=gate["retain"]-eps,
        changes=any(r["different_from_joint"] for r in filters if r["arm"]=="margin"))
    wins = next(d["negative"] for d in contrasts if d["reference"]=="raw" and d["metric"]=="check_lost")
    parts["boundary"] = dict(fitted=main["risk_bad"]<overview["guard"]["risk_bad"]-eps,
        wins=wins>=gate["transfer_wins"],
        **{arm:main["check_lost"]<overview[arm]["check_lost"]-eps for arm in ("raw","matched","mean")})
    parts["advantage"] = {arm:main["avg"]>overview[arm]["avg"]+eps for arm in ("matched","mean","linear")}
    decision = dict(**parts,expand=all(all(z.values()) for z in parts.values()))
    for name,rows in (("paired",pairs),("summary",summary),("contrast",contrasts),("actions",filters),
                      ("path",traces),("timing",timing),("events",events)):
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(decision, indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    run()
