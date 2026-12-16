"""Recompute per-stage outcomes and signed lag evidence from matched streams."""
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
out = here / "results"
outcome = here.parent / "matrix_endpoint_v178"
reference = here.parent / "matrix_retention_v171"
uniform = here.parent / "matrix_velocity_v175"


def load(path):
    spec = importlib.util.spec_from_file_location("metrics", path / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.out = out
    return module


diag = load(reference)
score = load(outcome).scores
read, save = diag.read, diag.save


def lookup(folder, seed, name):
    i = read(folder / "plan.json")["jobs"].index([seed, name])
    return read(folder / "results" / f"run-{i}.json")


def observations(stage):
    return [(a["step"], a["old_samples"]) for a in stage["observations"]]


def trajectory(x, seed, ref, tasks, activity):
    rule = x["rule"]
    assert x["info"] == ref["info"] and x["job"][:4] == ref["job"][:4] == [1, 3, 0, seed]
    assert len(x["stages"]) == 5
    grid = {}
    probes = []
    for t, (s, r) in enumerate(zip(x["stages"], ref["stages"], strict=True), 1):
        assert len(s["grid"]) == t == s["stage"] and s["epochs"] == 20
        assert s["steps"] == r["steps"] == 1420
        assert (s["replayed"], s["stored_groups"], observations(s)) == (
            r["replayed"], r["stored_groups"], observations(r))
        if rule != "reference":
            assert s["lr"] == r["lr"] == [[0, 0.05], [71, 0.1]] and s["selected_step"] == 1420
        for j, b in enumerate(s["grid"], 1):
            a = diag.scores(b)
            assert b["task"] == j and abs(s["all"][j-1]*100 - a["full"]) < 1e-5
            grid[t, j] = dict(correct=a["full"], within=a["within"], cross=a["cross"])
            tasks.append(dict(seed=seed, rule=rule, stage=t, task=j, **a))
        probes.extend(s["observations"])
    assert len(probes) == 92
    for name, predicate in (("all", lambda i: True), ("latter", lambda i: i > 710)):
        items = [dict(old_samples=p["old_samples"], **p["matrices"]) for p in probes if predicate(p["step"])]
        activity.append(dict(seed=seed, rule=rule, scope=name, **diag.work(items),
                             new_work=mean(z["new_descent"] for z in items),
                             old_work=mean(z["old_descent"] for z in items)))
    values = score(grid)
    assert abs(x["metrics"]["cl/avg_acc"]*100-values["ap"]) < 1e-5
    return dict(seed=seed, rule=rule, **values)


def inspect(x, seed, windows, stages):
    assert x["gpu"] == 5 and x["job"][-1] == 1
    for s in x["stages"]:
        t, q = s["stage"], s["checks"]
        log = q["windows"]
        assert len(log) == 45 and q["pairs"] == 1375 and q["steps"] == 1420
        assert q["peak"]["uphill"] == 0 and q["mean"]["work"] > 0 and s["history"] > 0
        last = 0
        for i, z in enumerate(log):
            assert z["count"] == z["end"]-last == (32 if i < 44 else 12)
            assert abs(z["lag"]) <= z["mass"]+1e-5 and 0 <= z["mass"] <= 1.00001
            assert 0 <= z["mean_ratio"] < 2 and 0 <= z["negative_fraction"] <= 1
            if not i and t == 1:
                assert abs(z["mean_ratio"]-1) < 1e-4
            windows.append(dict(seed=seed, stage=t, **z))
            last = z["end"]
        assert last == 1420
        for name in q["mean"]:
            assert abs(sum(z[name]*z["count"] for z in log)/1420-q["mean"][name]) < 1e-6
        stages.append(dict(seed=seed, stage=t, history=s["history"], lag_bytes=q["lag_bytes"],
                           lag=sum(z["lag"]*(z["count"]-1) for z in log)/1375,
                           negative_fraction=mean(z["negative_fraction"] for z in log),
                           first_lag=log[0]["lag"], last_lag=log[-1]["lag"], secs=s["secs"], **q["mean"]))


def analyze():
    config = read(here/"plan.json")
    assert config["frozen"] and config["jobs"] == [[73101, "paired"], [73102, "paired"]]
    tasks, activity, stages, windows, runs, contrasts = [], [], [], [], [], []
    methods = ["reference", "rms", "paired"]
    for i, (seed, rule) in enumerate(config["jobs"]):
        x = read(out/f"run-{i}.json")
        assert x["rule"] == rule
        inspect(x, seed, windows, stages)
        ref = lookup(uniform, seed, "rms")
        group = {}
        for raw in [lookup(reference, seed, "reference"), ref, x]:
            a = trajectory(raw, seed, ref, tasks, activity)
            group[a["rule"]] = a
            runs.append(a)
        names = list(a)[2:]
        for other in methods[:2]:
            delta = {k: group[rule][k]-group[other][k] for k in names}
            contrasts.append(dict(seed=seed, other=other, **delta))
    assert len(windows) == 450 and len(tasks) == 90 and len(stages) == 10
    assert len({z["history"] for z in stages}) == len({z["lag_bytes"] for z in stages}) == 1
    summary = [dict(rule=r, **diag.mean_of([z for z in runs if z["rule"] == r], names)) for r in methods]
    for table, data in (("runs", runs), ("tasks", tasks), ("summary", summary), ("contrasts", contrasts),
                        ("activity", activity), ("stages", stages), ("windows", windows)):
        assert all(math.isfinite(a) for row in data for a in row.values() if isinstance(a, float))
        save(table, data)
    def av(k, other="reference"):
        return round(mean(z[k] for z in contrasts if z["other"] == other), 7)
    f = [z for z in contrasts if z["other"] == "reference"]
    tests = dict(ap_each=all(z["ap"] > 0 for z in f), old_each=all(z["old"] > 0 for z in f),
                 ap=av("ap") >= 2, learn=av("learn") >= -1, last=av("last") >= -1,
                 uniform_ap=av("ap", "rms") >= -1, uniform_learn=av("learn", "rms") >= 1)
    result = dict(passed=all(tests.values()), tests=tests, runs=2, updates=14200, time_pairs=13750,
                  history=stages[0]["history"], lag_bytes=stages[0]["lag_bytes"])
    (out/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
    print((out/"summary.csv").read_text(), (out/"contrasts.csv").read_text(), sep="\n")


if __name__ == "__main__":
    analyze()
