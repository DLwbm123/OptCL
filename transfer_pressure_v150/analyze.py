"""Paired endpoint effects. No training dependencies or data needed."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
out = root/"results"
cfg = json.loads((root/"lock.json").read_text())
gate = cfg["gate"]
eps = gate["eps"]


def save(stem, rows):
    with (out/(stem+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(data):
    out = dict(probe=data["probe"], check=data["check"])
    for name, k in (("old","old"), ("new","new"), ("check","independent"), ("risk","selection")):
        s = data["scores"][name]
        assert 0 <= s["correct"] <= s["restricted"] <= s["within"] <= s["n"]
        out[k] = 100*s["correct"]/s["n"]
        for key in ("within", "other", "outside", "restricted", "lost", "won"):
            out[k+"_"+key] = 100*s[key]/s["n"]
        out[k+"_ce"] = s["ce"]
    out["avg"] = (out["old"]+out["new"])/2
    assert all(math.isfinite(v) for v in out.values())
    return out


def run():
    assert len(list(out.glob("pair-??.json"))) == 9
    pairs, candidates, solvers, actions, summary = [], [], [], [], []
    keys = ("old", "new", "avg", "old_within","new_within","old_other","new_other",
            "old_restricted","old_ce","new_ce","probe","check","independent","selection")
    for i in range(1,10):
        p = json.loads((out/f"pair-{i:02d}.json").read_text())
        tag = {k:p[k] for k in ("i","kind","order","seed")}
        assert p["split"]=="development" and p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3]
        assert [p["order"],p["seed"]] == cfg["pairs"][(i-1)//3]
        assert p["steps"]==cfg["steps"]["language" if p["kind"]=="language" else "vision"]
        d = p["plan"]
        arms = p["arms"]
        assert list(arms)==cfg["arms"]
        actual = d["primary"]
        ev = d["evidence"]
        assert actual in ("base","linear","repair")
        assert d["corrected"] == (actual=="repair" and ev["repair"]["length"]>0)
        assert abs(arms["base"]["probe"]-d["pressure"]) < 1.e-6
        for k,s in ev.items():
            candidates.append(dict(**tag, candidate=k, **s))
            assert s["valid"] == (s["native"]<=0 and s["teacher"]<=0)
            if k==actual:
                assert s["valid"] and s["change"]<=0
                assert abs(arms["corrected"]["probe"]-s["pressure"]) < eps
        for k,s in d["solvers"].items():
            solvers.append(dict(**tag, candidate=k, **s))
            assert s["dual"] <= s["objective"]+eps
            if k!="raw":
                assert s["budget"]<=0
            if k in ("linear","repair"):
                assert abs(s["gap"]-max(0.,s["objective"]-s["dual"]))<eps
        if actual in arms:
            assert arms[actual]==arms["corrected"]
        assert arms["reject"]==(arms["linear"] if ev["linear"]["valid"] and ev["linear"]["change"]<=0 else arms["base"])
        actions.append(dict(**tag, selected=actual, needed="repair" in ev, changed=d["changed"],
                   differs_from_reject=d["corrected"], learn_seconds=d["learn_seconds"],
                   all_seconds=d["all_seconds"], seconds=p["seconds"], peak_mib=p["peak_mib"]))
        ref = metrics(arms["base"])
        for arm,r in arms.items():
            vals = metrics(r)
            if arm in ("reject","corrected"):
                assert vals["probe"]<=ref["probe"]+eps
            for k in ("old","new","selection","independent"):
                assert abs((vals[k]-ref[k])-(vals[k+"_won"]-vals[k+"_lost"]))<eps
            pairs.append(dict(**tag, arm=arm, initial=p["initial"]["seen"], **vals,
                **{"delta_"+k:vals[k]-ref[k] for k in keys}))
    overall = {}
    for kind in ["all"]+cfg["settings"]:
        for arm in cfg["arms"]:
            sub = [r for r in pairs if r["arm"]==arm and kind in ("all",r["kind"])]
            assert len(sub) == (9 if kind=="all" else 3)
            values = {k:mean(r[k] for r in sub) for k in list(sub[0])[5:]}
            row = dict(kind=kind,arm=arm,**values,
                old_wins=sum(r["delta_old"]>eps for r in sub),
                both=sum(r["delta_old"]>eps and r["delta_new"]>=-eps for r in sub),
                unsafe=sum(r["delta_new"]<gate["worst_new"]-eps for r in sub),
                worst=min(r["delta_new"] for r in sub))
            summary.append(row)
            if kind=="all":
                overall[arm]=row
    main,raw = overall["corrected"],overall["raw"]
    performance = dict(old=main["delta_old"]>=gate["old"]-eps,
        wins=main["old_wins"]>=gate["old_wins"],
        per_model=all(r["delta_old"]>eps for r in summary if r["arm"]=="corrected" and r["kind"]!="all"),
        new=main["delta_new"]>=gate["mean_new"]-eps, worst=main["unsafe"]==0)
    preserves = dict(available=raw["delta_old"]>eps,
        retains=main["old"]-raw["old"]>=gate["retain"]-eps,
        improves=main["new"]-raw["new"]>=gate["improve"]-eps)
    controls = dict(check=main["check"]<raw["check"]-eps,
        **{a:main["avg"]>overall[a]["avg"]+eps for a in ("half","local","linear","reject")})
    verdict = dict(basic=performance, vs_original=preserves, controls=controls,
         repair_attempted=sum(r["needed"] for r in actions),
         repair_changed=sum(r["differs_from_reject"] for r in actions),
         written=sum(r["changed"] for r in actions),
         expand=all(performance.values()) and all(preserves.values()) and all(controls.values()))
    for name,rows in (("paired",pairs),("summary",summary),("candidates",candidates),
                      ("solver",solvers),("actions",actions)):
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict)


if __name__=="__main__":
    run()
