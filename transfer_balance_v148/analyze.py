"""Rebuild the prespecified tests from the public, aggregate branch records only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
out = ROOT/"results"
cfg = json.loads((ROOT/"lock.json").read_text())
gate = cfg["gate"]
eps = gate["eps"]
arms = cfg["arms"]
times = ("now", "five", "end")


def save(stem, rows):
    with (out/(stem+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_metrics(row, ref):
    m = {}
    for k in ("risk", "check", "old", "new"):
        v = row[k]
        total = v["n"]
        assert v["correct"] == ref[k]["correct"] + v["won"] - v["lost"]
        assert 0 <= v["correct"] <= v["restricted"] <= v["within"] <= total
        assert 0 <= v["strict_lost"] <= v["risk"]*total + 1.e-9
        assert 0 <= v["risk"] <= 2 and 0 <= v["ce"] and math.isfinite(v["ce"])
        m[k] = 100*v["correct"]/total
        m[k+"_ce"] = v["ce"]
        m[k+"_risk"] = v["risk"]
        for metric in ("lost", "won", "strict_lost", "within", "restricted", "outside", "other", "tie"):
            m[k+"_"+metric] = 100*v[metric]/total
    m["avg"] = (m["old"]+m["new"])/2
    return m


def load():
    assert len(list(out.glob("pair-??.json"))) == 9
    rows, checks, signs, resources = [], [], [], []
    for i in range(1, 10):
        p = json.loads((out/f"pair-{i:02d}.json").read_text())
        tag = {k: p[k] for k in ("i", "kind", "order", "seed")}
        assert p["i"] == i and p["split"] == "development"
        assert p["kind"] == cfg["settings"][(i-1)%3]
        assert [p["order"], p["seed"]] == cfg["pairs"][(i-1)//3]
        model = "language" if p["kind"] == "language" else "vision"
        n = 300 if model == "language" else 500
        assert p["steps"] == cfg["steps"][model]
        assert p["cuts"] == [k*cfg["cut"][model] for k in cfg["multiples"]]
        resources.append(dict(**tag, seconds=p["seconds"], peak_mib=p["peak_mib"]))
        ends = []
        for cut in p["cuts"]:
            key = str(cut)
            detail, data = p["actions"][key], p["branches"][key]
            assert set(data) == set(arms) and detail["step"] == cut
            assert all(len(data[a]) == 3 for a in arms)
            ends.append({k: data["base"][-1][k]["correct"] for k in ("old", "new")})
            if detail["fallback"]:
                assert not detail["effective"]
            for arm in arms[1:]:
                d = detail["arms"][arm]
                assert d["accepted"] == (d["linear"] <= 0 and d["teacher"] <= 0)
                assert max(d["chord_error"], d["norm_error"]) < 1.e-5
                if arm in ("directed", "random"):
                    test = detail["checks"][arm]
                    assert max(test[k] for k in ("old_error", "new_error", "distance_error")) < 1.e-6
                    if not detail["effective"]:
                        assert data[arm] == data["pilot"]
                else:
                    test = dict(distance_error=0., old_error=0., new_error=0., relative_move=0.)
                checks.append(dict(**tag, cut=cut, arm=arm, **d, **test, **detail["stats"],
                                   **{k: detail[k] for k in ("right", "pilot_recovery", "match_error",
                                       "effective", "fallback", "active", "count", "risk_grad",
                                       "pilot_seconds", "risk_seconds", "total_seconds")}))
            for d, when in enumerate(times):
                ref = data["base"][d]
                assert all(ref[k]["n"] == n for k in ("old", "new"))
                assert all(ref[k]["n"] == cfg["hold_per_class"][model]*(15 if model=="language" else 10)//2
                           for k in ("check", "risk"))
                base = read_metrics(ref, ref)
                for arm in arms:
                    m = read_metrics(data[arm][d], ref)
                    delta = {"delta_"+k: m[k]-base[k] for k in ("old", "new", "avg", "old_within",
                             "new_within", "old_restricted", "new_restricted", "old_ce", "new_ce")}
                    rows.append(dict(**tag, cut=cut, when=when, arm=arm, initial=p["initial"]["seen"], **m, **delta))
                if when=="now":
                    values = {"pilot": read_metrics(data["pilot"][0], ref)}
                    values.update((name, read_metrics(v, ref)) for name, v in p["diagnostic"][key].items())
                    sign = dict(**tag, cut=cut)
                    for k in ("old", "new", "old_ce", "new_ce"):
                        f, r, u, v = [values[z][k] for z in ("pilot", "reverse", "plus", "minus")]
                        sign[k+"_odd"] = (f-r)/2
                        sign[k+"_even"] = (f+r)/2 - base[k]
                        sign[k+"_random_even"] = (u+v)/2 - base[k]
                    signs.append(sign)
        assert ends[0] == ends[1]
    return rows, checks, signs, resources


def avg(rows, key):
    return mean(r[key] for r in rows)


def group(rows, keys, fields, extras=None):
    index = {}
    for r in rows:
        index.setdefault(tuple(r[k] for k in keys), []).append(r)
    result = []
    for tag, group_rows in index.items():
        values = dict(zip(keys, tag))
        values.update((k, avg(group_rows, k)) for k in fields)
        if extras is not None:
            values.update(extras(group_rows))
        result.append(values)
    return result


def analyze():
    raw, checks, signs, resources = load()
    fields = list(raw[0])[7:]
    paired = group(raw, ("i", "kind", "order", "seed", "when", "arm"), fields,
                   lambda g: dict(min_new=min(x["delta_new"] for x in g)))
    assert len(raw) == 270 and len(paired) == 135 and len(checks) == 72
    summary = []
    for kind in ["all"]+cfg["settings"]:
        sub = [r for r in paired if kind in ("all", r["kind"])]
        for row in group(sub, ("when", "arm"), fields, lambda g: dict(
                n=len(g), wins=sum(x["delta_old"] > eps for x in g),
                worst=min(x["min_new"] for x in g), unsafe=sum(x["min_new"] < gate["min_new"]-eps for x in g))):
            summary.append(dict(kind=kind, **row))
    contrasts = []
    for when in times:
        table = {(r["i"], r["arm"]): r for r in paired if r["when"] == when}
        def difference(i, arm, k):
            return table[i, "directed"][k] - table[i, arm][k]
        for arm in ("pilot", "random", "half", "base"):
            sub = []
            for i in range(1, 10):
                sub.append({k: difference(i, arm, k) for k in ("old", "new", "avg", "risk_risk",
                    "check_risk", "check_strict_lost", "check_lost", "new_lost", "new_strict_lost", "new_ce")})
            contrasts.append(dict(when=when, against=arm, **{k: avg(sub,k) for k in sub[0]},
                    fit_wins=sum(r["risk_risk"] < -eps for r in sub),
                    check_wins=sum(r["check_risk"] < -eps for r in sub),
                    old_wins=sum(r["old"] > eps for r in sub), new_wins=sum(r["new"] > eps for r in sub)))
    compare = {(r["when"],r["against"]):r for r in contrasts}
    current = compare["now","pilot"]
    init = [compare["now",a] for a in ("pilot", "random")]
    main = {(r["when"],r["arm"]):r for r in summary if r["kind"]=="all"}
    pilot, directed = [main["end",a] for a in ("pilot","directed")]
    effective = sum(r["effective"] for r in checks if r["arm"]=="directed")
    mechanism = dict(moved=effective >= gate["active"], risk_fit=current["fit_wins"] >= gate["wins"],
        risk_check=current["check_wins"] >= gate["wins"] and all(r["check_risk"] < -eps for r in init),
        flips=all(r["check_strict_lost"] < -eps for r in init))
    outcome = dict(pilot_gains=pilot["delta_old"]>eps,
        retains=directed["delta_old"]>eps and compare["end","pilot"]["old"]>=gate["old_floor"]-eps,
        improves=compare["end","pilot"]["new"]>=gate["new_gain"]-eps,
        vs_random=compare["end","random"]["avg"]>eps, vs_half=compare["end","half"]["avg"]>eps,
        new_mean=directed["delta_new"]>=gate["mean_new"]-eps, new_worst=directed["unsafe"]==0)
    d = dict(effective=effective, mechanism=mechanism, outcome=outcome,
             expand=all(mechanism.values()) and all(outcome.values()))
    for name, rows in (("cuts",raw), ("paired",paired), ("summary",summary), ("checks",checks),
                       ("signs",signs), ("contrasts",contrasts), ("resources",resources)):
        save(name, rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__ == "__main__":
    analyze()
