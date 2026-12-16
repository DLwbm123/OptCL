"""Paired evaluation of complete streams only, with explicit task masks."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

names = {1: "CIFAR-10 Class-IL", 2: "CIFAR-100 Task-IL", 3: "CIFAR-100 Class-IL"}
measures = ("ap", "af", "old", "learn", "last", "first", "end_af", "unmasked",
            "minutes", "steps", "elapsed_min", "peak_mib", "transfer_bytes")


def read(path):
    return json.loads(path.read_text())


def save(out, name, rows):
    with (out/f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def check_stage(s, b, rate, batches, arm, history_check=None):
    assert s["steps"] == s["epochs"]*batches and s["peak"] > 0
    assert s["secs"] > 0 and s["exit_s"] >= 0
    if b == 2:
        assert 1 <= s["selected_epoch"] <= s["epochs"] <= 200
    else:
        assert s["epochs"] == (20 if b == 1 else 50)
    if arm:
        assert s["private_restore"] == (b == 2)
        if b == 2:
            assert s["selected_step"] == s["selected_epoch"] * batches
            assert all(j % batches == 0 and abs(v - rate * .5**k) < 1e-8
                       for k, (j, v) in enumerate(s["lr"]))
            assert s["lr"][0][0] == 0
        else:
            assert s["selected_step"] == s["steps"]
            warm = s["epochs"]//10
            assert len(s["lr"]) == warm
            assert all(j == batches*i and abs(v - rate*(i+1)/warm) < 1e-8
                       for i, (j, v) in enumerate(s["lr"]))
        assert s["checks"]["steps"] == s["steps"] and s["checks"]["blocks"] == (6 if b == 2 else 22)
        assert s["continuity_only"] and s["history"] == 4*s["checks"]["blocks"]
        if history_check is None:
            assert s["optimizer_history"] == 0
        else:
            history_check(s)
        assert s["checks"]["mean"]["gradient_work"] > 0


def score(record, plan, row, cells, bench, role, device, kind="formal", history_check=None):
    job = record["job"]
    b, r, order, seed, arm = job
    assert b == bench and r == (0 if b == 2 else 3) and order == 0
    assert record["gpu"] == device
    assert (not arm) == (record["rule"] == "reference")
    n = 5 if b == 1 else 10
    z = record["stages"]
    info = record["info"]
    assert len(z) == len(info["sequence"]) == n
    train, holdout = ((10000, 2000) if b == 1 else
                      (4275 if b == 2 else 4500, 500) if kind == "development" else
                      (4750 if b == 2 else 5000, 1000))
    assert info["train"] == [train]*n and info["tests"] == [holdout]*n
    assert sorted(sum(info["sequence"], [])) == list(range(10 if b == 1 else 100))
    assert all(len(q) == (2 if b == 1 else 10) for q in info["sequence"])
    batch = 64 if b == 2 else 128
    tag = dict(benchmark=names[b], role=role, seed=seed, row=row, gpu=device)
    accuracy = []
    for t, stage in enumerate(z, 1):
        assert stage["stage"] == t
        check_stage(stage, b, plan["rate"], math.ceil(train/batch), arm, history_check)
        a = stage["masked"] if b == 2 else stage["all"]
        assert len(a) == len(stage["all"]) == t
        assert all(0 <= v <= 1 and abs(v*holdout-round(v*holdout)) < 1e-3 for v in a+stage["all"])
        values = [100*v for v in a]
        accuracy.append(values)
        for j, v in enumerate(values, 1):
            cells.append(dict(**tag, stage=t, task=j, hits=round(a[j-1]*holdout), n=holdout,
                              accuracy=v, unmasked=100*stage["all"][j-1], epochs=stage["epochs"],
                              selected=stage.get("selected_epoch", stage["epochs"]), steps=stage["steps"]))
    diag = [a[-1] for a in accuracy]
    end = accuracy[-1]
    end_af = mean(max(a[j] for a in accuracy[j:])-end[j] for j in range(n-1))
    origin = record["metrics"]
    assert abs(origin["cl/avg_acc"]-mean(z[-1]["all"])) < 1e-6
    assert abs(origin["cl/forgetting"]-z[-1]["af"]) < 1e-6
    af = end_af if b == 2 else origin["cl/forgetting"]*100
    values = dict(ap=mean(end), af=af, old=mean(end[:-1]), learn=mean(diag), last=end[-1],
                  first=end[0], end_af=end_af, unmasked=100*mean(z[-1]["all"]),
                  minutes=sum(s["secs"]+s["exit_s"] for s in z)/60, steps=sum(s["steps"] for s in z),
                  elapsed_min=record["elapsed"]/60, peak_mib=max(s["peak"] for s in z)/2**20,
                  transfer_bytes=max(s.get("optimizer_history", s["history"]) for s in z[:-1]))
    assert all(math.isfinite(q) for q in values.values())
    return dict(**tag, **values)


def compare(folder, bench, pairs, kind, prefix="", candidate="rms", history_check=None):
    plan = read(folder/"plan.json")
    out = folder/"results"
    assert plan["frozen"] and 0 < plan["tolerance"] <= 2.5
    cells, runs, paired, summary = [], [], [], []
    for (i, old, gpu0), (j, new, gpu1) in pairs:
        assert old["info"] == new["info"] and old["job"][:-1] == new["job"][:-1]
        assert old["job"][-1] == 0 and new["job"][-1] == 1
        assert new["job"] == plan["jobs"][j] and new["rule"] == candidate
        assert gpu1 == plan["devices"][j]
        if kind == "development":
            assert gpu0 == gpu1
        ref = score(old, plan, i, cells, bench, "FOGO", gpu0, kind)
        cur = score(new, plan, j, cells, bench, candidate, gpu1, kind, history_check)
        runs.extend([ref, cur])
        d = {k: cur[k]-ref[k] for k in measures}
        n = len(old["stages"])
        assert abs((n-1)*d["old"]+d["last"]-n*d["ap"]) < 1e-5
        paired.append(dict(benchmark=names[bench], seed=cur["seed"], baseline=i, row=j, **d))
    count = len(paired)
    assert len({r["seed"] for r in paired}) == count >= 2
    for label in ("FOGO", candidate, "delta"):
        z = paired if label == "delta" else [x for x in runs if x["role"] == label]
        summary.append(dict(benchmark=names[bench], role=label, n=count,
                            **{k: mean(r[k] for r in z) for k in measures},
                            **{k+"_sd": stdev(r[k] for r in z) for k in measures}))
    win = sum(q["ap"] > 1e-8 for q in paired)
    diff = summary[-1]
    checks = dict(mean_ap=diff["ap"] >= plan["ap_gain"]-1e-8,
                  wins=win >= plan.get("min_wins", count if kind == "development" else 4),
                  old=diff["old"] > 1e-8, af=diff["af"] < -1e-8,
                  learn=diff["learn"] >= -plan["tolerance"]-1e-8,
                  last=diff["last"] >= -plan["tolerance"]-1e-8)
    result = dict(benchmark=names[bench], kind=kind, passed=all(checks.values()), criteria=checks,
                  ap_higher=diff["ap"] > 1e-8, ap_wins=win, pairs=count,
                  candidate_steps=sum(z["steps"] for z in runs if z["role"] == candidate))
    for f, table in [("runs", runs), ("cells", cells), ("paired", paired), ("summary", summary)]:
        save(out, prefix+f, table)
    (out/(prefix+"decision.json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
    for z in summary:
        print(z["role"], {k: round(z[k], 4) for k in measures[:7]})
    return result
