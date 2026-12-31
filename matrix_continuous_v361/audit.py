"""Joint checks on the frozen comparison, with no training imports."""
import json
import statistics
from pathlib import Path

import analyze

root = Path(__file__).resolve().parent
out = root / "results"


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    plan = json.loads((root / "plan.json").read_text())
    rows, _, _ = analyze.analyze(plan, False)
    scores = {r["rule"]:r for r in rows}
    assert len(scores) == len(rows) == 6
    assert len({r["device"] for r in rows}) == 1
    low = scores["low"]
    differences = {name:{k:low[k]-row[k] for k in ("ap","old","learn","last","end_loss","worst_old")}
                   for name,row in scores.items() if name != "low"}
    tests = {k+"_vs_reference":differences["reference"][k] >= -1.
             for k in ("ap","learn","last")}
    tests.update({k+"_vs_none":differences["none"][k] > 0. for k in ("ap","old")})
    metrics = {}
    for row in rows:
        name = row["rule"]
        r = json.loads((out / f"run-{row['row']}.json").read_text())
        assert sum(s["steps"] for s in r["stages"]) == 780
        if name == "reference":
            prev = None
            for s in r["stages"]:
                a = s["checks"]
                assert a["steps"] == s["steps"] and a["loaded"] == prev
                prev = a["centers"]
            continue
        n = 0
        for j,s in enumerate(r["stages"]):
            n += s["steps"]
            a = s["checks"]
            assert a["tick"] == n
            assert a["samples"] == (0 if name=="none" else (n+9)//10)
            assert a["changes"] == (j if name=="boundary" else 0 if name=="none" else n//20)
            v = a["totals"]
            assert v["count"] == n*52
            if name == "none" or (name=="boundary" and j==0):
                assert v["changed"] == 0
        q = r["filters"]
        metrics[name] = dict(motion_sq=v["motion_sq"],work=v["work"],
                             correction_sq=v["correction_sq"],uphill_fraction=v["uphill"]/v["count"],
                             state_mib=a["history_bytes"]/2**20)
        if q:
            assert [item["tick"] for item in q] == list(range(20,781,20))
            if name == "matched":
                err=max(f["low_gap"] for f in q)
                assert err <= 1.e-5
                metrics[name]["max_mean_shrinkage_gap"] = err
            if name in ("full","matched","low"):
                # The last refresh has no effect on training.
                metrics[name].update({k:statistics.mean(f[k] for f in q[:-1])
                                      for k in ("mean_alpha","mean_reduction","outside")})
    def initial(name):
        run = json.loads((out / ("run-%d.json" % scores[name]["row"])).read_text())
        return run["stages"][0]["hits"]
    assert initial("boundary")==initial("none")
    result=dict(primary="low",delta=differences,criteria=tests,pass_all=all(tests.values()),
                total_steps=6*780,device=low["device"],development_only=True,metrics=metrics)
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Development expansion screen",tests,result["pass_all"])


if __name__=="__main__":
    main()
