"""Verify the ten trajectories and compute the frozen comparisons. Standard library."""
from pathlib import Path
import csv
import json
import math
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
cfg=json.loads((root/"lock.json").read_text())
prev=json.loads((root.parent/"transfer_pilot_v130"/"lock.json").read_text())
th=cfg["thresholds"]
estimators=("signed","energy","unsigned")
arms=cfg["arms"]
settings=cfg["settings"]


def audit(r):
    key=r["setting"]
    assert r["steps"]==[prev[key if key in prev else "vision"]["steps"]]*2
    assert r["split"]=="development" and 0<=r["initial"]<=100
    expected=set(arms)|{p+s for p in cfg["probes"] for s in ("_plus","_minus")}
    assert set(r["scores"])==set(r["predictions"])==expected
    assert all(0<=s[k]<=100 for s in r["scores"].values() for k in ("old","new"))
    assert set(r["choices"])=={"raw","fixed","energy","unsigned","direction"}
    assert set(r["certificates"])==set(r["choices"])-{"raw"}
    for name,c in r["certificates"].items():
        assert c["orthogonal"]<2e-5 and c["feasibility"]<2e-5 and c["kkt"]<1e-6
        assert c["length"]<=1.00002
    for name,c in r["choices"].items():
        assert len(c["trials"])==len(cfg["fractions"])
        assert c["trials"][-1]==r["initial_loss"]
        assert c["alpha"]==cfg["fractions"][c["trials"].index(min(c["trials"]))]
        assert 0<=c["share_early"]<=1.00001
        if name=="fixed":
            assert c["share_early"]==0.
        if c["alpha"]==0.:
            assert r["scores"][name]==r["scores"]["rollback"]
    if r["choices"]["direction"]["alpha"]==1.:
        assert r["scores"]["direction"]==r["scores"]["no_check"]
    for k in expected:
        assert all(math.isfinite(x) for x in [*r["scores"][k].values(),*r["predictions"][k].values()])


def measure(r):
    rows,probes=[],[]
    tag=dict(setting=r["setting"],order=r["order"],seed=r["seed"])
    for arm in arms:
        score=r["scores"][arm]
        choice=r["choices"].get(arm)
        rows.append(dict(**tag,arm=arm,initial=r["initial"],**score,
                         average=(score["old"]+score["new"])/2,
                         forgetting=r["initial"]-score["old"],
                         alpha=choice["alpha"] if choice else None,
                         early_energy=choice["share_early"] if choice else None,
                         **r["predictions"][arm]))
    for probe in cfg["probes"]:
        a,b=probe+"_plus",probe+"_minus"
        # Positive differences always prefer PLUS. A predicted tie is a miss.
        dp={k:r["predictions"][b][k]-r["predictions"][a][k] for k in estimators}
        t,u=r["scores"][a],r["scores"][b]
        probes.append(dict(**tag,probe=probe,old=t["old"]-u["old"],
                           loss=u["loss"]-t["loss"],restricted=u["restricted"]-t["restricted"],
                           **dp))
    return rows,probes


def count(items,key="old"):
    selected=[z for z in items if abs(z[key])>(1.e-6 if key=="old" else 1.e-10)]
    return dict(n=len(selected),**{k:sum(z[key]*z[k]>0 for z in selected) for k in estimators})


def predictions(probes):
    result={}
    for k in ("old","loss","restricted"):
        result[k]=dict(all=count(probes,k),
                       by_model={s:count([p for p in probes if p["setting"]==s],k) for s in settings},
                       by_probe={s:count([p for p in probes if p["probe"]==s],k) for s in cfg["probes"]})
    totals=result["old"]["all"]
    models=result["old"]["by_model"]
    n=totals["n"]
    passed=(n>=th["min_nonzero"] and totals["signed"]>=th["min_accuracy"]*n and
            totals["signed"]-max(totals["energy"],totals["unsigned"])>=th["gain"]*n and
            sum(2*w["signed"]>=w["n"]>0 for w in models.values())>=th["models"])
    result["passed"]=passed
    return result


def evaluate(rows):
    results={}
    for s in settings:
        groups={arm:[r for r in rows if r["setting"]==s and r["arm"]==arm] for arm in arms}
        assert all(len(v)==2 for v in groups.values())
        delta={}
        for name in arms:
            pairs=list(zip(groups["direction"],groups[name]))
            assert all(a["seed"]==b["seed"] for a,b in pairs)
            delta[name]={k:mean(a[k]-b[k] for a,b in pairs) for k in ("old","new","average")}
            delta[name]["per_pair"]=[a["average"]-b["average"] for a,b in pairs]
        base=delta["base"]
        checks=dict(old=base["old"]>=th["old"],new=base["new"]>=th["new"],
                    average=base["average"]>=th["mean"],both_positive=min(base["per_pair"])>0)
        checks.update({k:delta[k]["average"]>=th["extra"] for k in ("rollback","raw","energy","unsigned")})
        effects={k:delta[k]["average"]>=th["extra"] for k in ("fixed","no_check")}
        results[s]=dict(checks=checks,passed=all(checks.values()),component_gain=effects,delta=delta)
    return results


def table(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    jobs=[(kind,order,seed) for order,seed in cfg["pairs"] for kind in settings]
    assert len(jobs)==len(list(out.glob("pair-*.json")))==10
    rows,probes=[],[]
    for i,job in enumerate(jobs,1):
        record=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert tuple(record[k] for k in ("setting","order","seed"))==job
        audit(record)
        a,b=measure(record)
        rows.extend(a)
        probes.extend(b)
    assert len(rows)==100 and len(probes)==40
    predictive=predictions(probes)
    results=evaluate(rows)
    qualifies=predictive["passed"] and sum(z["passed"] for z in results.values())>=th["models"]
    report=dict(predictive=predictive,results=results,qualifies=qualifies)
    table("scores.csv",rows)
    table("probes.csv",probes)
    (out/"decision.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(predictive["old"])
    for key,z in results.items():
        print(key,z["passed"],[name for name,h in z["checks"].items() if not h])
    print("qualifies",qualifies)


if __name__=="__main__":
    main()
