"""Offline paired analysis of the frozen, single-seed, two-order PACS screen."""
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
out = here / "results"
domains = {"art_painting": (165, 164), "photo": (135, 135),
           "cartoon": (180, 188), "sketch": (300, 313)}
rules = ["none", "endpoint", "fixed", "step", "path", "safe"]
candidates = rules[2:]
# Sign convention for every row is candidate minus control.
comparisons = [
    ("safe", "endpoint", "primary"),
    ("safe", "path", "mechanism"),
    ("path", "step", "mechanism"),
    ("fixed", "step", "exploratory"),
    *((arm, "endpoint", "exploratory") for arm in candidates if arm != "safe"),
    *((arm, "none", "exploratory") for arm in rules[1:]),
]
metrics = ("ap", "old", "end_loss", "learn", "last", "worst_old", "worst", "af",
           "first", "old_at2", "new_at2", "first_drop", "old_learn")
costs = ("time", "training", "switching", "peak_mib", "working_mib", "state_mib",
         "motion_sq", "motion_rms", "proposed_sq", "work", "uphill_rate",
         "later_motion_sq", "later_motion_rms", "later_proposed_sq", "later_work",
         "later_uphill_rate", "later_projection_rate", "trial_max_norm", "trial_max_work")


def validate_plan(plan):
    if not __debug__:
        raise RuntimeError("Run without -O to enable all validation checks")
    assert plan["frozen"] and plan["development_only"] and plan["version"] == 359
    assert plan["primary"] == "safe" and plan["controls"] == rules
    assert plan["models"] == ["cnn", "transformer"] and plan["orders"] == [2, 3]
    assert plan["seeds"] == [496711] and plan["tasks"] == 4
    assert plan["phase"] == 4 and plan["split"] == "decision"
    assert plan["replay_owner"] is None
    jobs = [([4, m, o, s], r) for s, o, m, r in
            product(plan["seeds"], plan["orders"], range(2), rules)]
    assert list(zip(plan["jobs"], plan["rules"], strict=True)) == jobs


def check_finite(x):
    if isinstance(x, dict):
        for v in x.values():
            check_finite(v)
    elif isinstance(x, list):
        for v in x:
            check_finite(v)
    elif isinstance(x, float) and not math.isfinite(x):
        raise ValueError("Non-finite measurement")


def score(record):
    a = [[100*h/n for h, n in zip(s["hits"], s["total"], strict=True)]
         for s in record["stages"]]
    last = a[-1]
    diag = [v[-1] for v in a]
    d = dict(ap=mean(last), old=mean(last[:-1]), end_loss=mean(diag[j]-last[j] for j in range(3)),
             learn=mean(diag), last=last[-1], worst_old=min(last[:-1]), worst=min(last),
             af=mean(max(stage[j] for stage in a[j:])-last[j] for j in range(3)),
             first=last[0], old_at2=a[1][0], new_at2=a[1][1], first_drop=a[0][0]-a[1][0],
             old_learn=mean(diag[:-1]))
    assert abs(d["ap"] - d["learn"] + .75*d["end_loss"]) < 1.e-10
    return d


def check_first(first, base):
    for k in ("hits", "total", "steps", "nparam"):
        assert first[k] == base[k], k
    a, b = first["checks"]["totals"], base["checks"]["totals"]
    assert a.keys() == b.keys()
    for k in a:
        assert math.isclose(a[k], b[k], rel_tol=1.e-6, abs_tol=1.e-8), k


def read_run(plan, i, record, first, cells, checks):
    check_finite(record)
    phase, m, order, seed = job = plan["jobs"][i]
    rule = plan["rules"][i]
    model = plan["models"][m]
    seq = list(domains)[::1 if order == 2 else -1]
    if rule=="safe": assert record["reference"]=="realized"
    assert record["row"] == i and record["job"] == job
    assert (record["phase"], record["order"], record["seed"]) == (phase, order, seed)
    assert (record["rule"], record["model"], record["sequence"]) == (rule, model, seq)
    assert len(record["stages"]) == 4 and record["elapsed"] > 0
    for key in ("version", "split", "parameters"):
        assert record[key] == plan[key], key
    tag = dict(row=i, model=model, order=order, seed=seed, rule=rule, device=record["device"])
    rows = []
    for j, stage in enumerate(record["stages"]):
        a = stage["checks"]
        q, extra = a["totals"], a["extra"]
        steps = domains[seq[j]][0]
        assert stage["stage"] == j+1 and stage["steps"] == a["steps"] == steps
        assert a["blocks"] == (21, 52)[m] and q["count"] == steps*a["blocks"]
        assert stage["state"] == a["history_bytes"]
        assert min(a["working_bytes"], stage["state"], stage["peak"], stage["loop"],
                   stage["switch"], q["motion_sq"], q["proposed_sq"]) >= 0
        assert 0 <= q["uphill"] <= q["count"]
        assert 0 <= extra["projection_count"] <= q["count"]
        if rule == "safe":
            assert max(extra["trial_max_norm"], extra["trial_max_work"]) <= .001
        assert stage["total"] == [domains[k][1] for k in seq[:j+1]]
        for t, (h, n) in enumerate(zip(stage["hits"], stage["total"], strict=True)):
            assert isinstance(h, int) and 0 <= h <= n
            cells.append(dict(**tag, stage=j+1, task=t+1, domain=seq[t], hits=h,
                              total=n, percent=100*h/n))
        rows.append(dict(**tag, stage=j+1, domain=seq[j], steps=steps, blocks=a["blocks"],
                         training=stage["loop"], switching=stage["switch"],
                         peak_mib=stage["peak"]/2**20, working_mib=a["working_bytes"]/2**20,
                         state_mib=stage["state"]/2**20, count=q["count"],
                         motion_sq=q["motion_sq"], proposed_sq=q["proposed_sq"],
                         motion_rms=math.sqrt(q["motion_sq"]/steps), work=q["work"],
                         uphill=q["uphill"], uphill_rate=q["uphill"]/q["count"],
                         projection_count=extra["projection_count"],
                         trial_max_norm=extra["trial_max_norm"],
                         trial_max_work=extra["trial_max_work"],
                         path_sum=extra.get("path_sum"), base_work=extra.get("base_work"),
                         delta_sq=extra.get("delta_sq")))
    check_first(record["stages"][0], first)
    checks.extend(rows)
    stats = dict(time=record["elapsed"])
    for k in ("training", "switching"):
        stats[k] = sum(row[k] for row in rows)
    for k in ("peak_mib", "working_mib", "state_mib", "trial_max_norm", "trial_max_work"):
        stats[k] = max(row[k] for row in rows)
    for prefix, data in (("", rows), ("later_", rows[1:])):
        totals = {k:sum(row[k] for row in data)
                  for k in ("motion_sq", "proposed_sq", "work", "uphill", "count", "steps")}
        if prefix:
            stats["later_projection_rate"] = sum(r["projection_count"] for r in data)/totals["count"]
        for k in ("motion_sq", "proposed_sq", "work"):
            stats[prefix+k] = totals[k]
        stats[prefix+"motion_rms"] = math.sqrt(totals["motion_sq"]/totals["steps"])
        stats[prefix+"uphill_rate"] = totals["uphill"]/totals["count"]
    return dict(**tag, **score(record), **stats)


def read_all(plan):
    files = [out/f"run-{i}.json" for i in range(len(plan["jobs"]))]
    missing = [i for i, path in enumerate(files) if not path.is_file()]
    if missing:
        raise SystemExit(f"Incomplete study. Missing {len(missing)} rows: {missing}")
    runs, cells, checks = [], [], []
    for i, path in enumerate(files):
        r = json.loads(path.read_text())
        if plan["rules"][i] == "none":
            first = r["stages"][0]
        try:
            runs.append(read_run(plan, i, r, first, cells, checks))
        except (AssertionError, KeyError, TypeError, ValueError) as ex:
            raise ValueError(f"Invalid run {i}: {ex}") from ex
    assert len({r["device"] for r in runs}) == 1
    assert len(runs) == 24 and len(cells) == 240 and len(checks) == 96
    assert sum(s["steps"] for s in checks) == 18720
    return runs, cells, checks


def compare(plan, runs):
    table = {(r["model"], r["order"], r["rule"]):r for r in runs}
    assert len(table) == len(runs)
    averages, pairs, summary = [], [], []
    for model in plan["models"]:
        for rule in rules:
            for order in [*plan["orders"], "both"]:
                selected = plan["orders"] if order == "both" else [order]
                group = [table[model, o, rule] for o in selected]
                averages.append(dict(model=model, rule=rule, order=order, n_orders=len(group),
                                     **{k:mean(r[k] for r in group) for k in metrics+costs}))
        for candidate, control, role in comparisons:
            tag = dict(model=model, candidate=candidate, control=control, role=role)
            group = []
            for order in plan["orders"]:
                a, b = table[model, order, candidate], table[model, order, control]
                group.append(dict(**tag, order=order, seed=a["seed"],
                                  candidate_row=a["row"], control_row=b["row"],
                                  **{k:a[k]-b[k] for k in metrics+costs}))
            pairs.extend(group)
            summary.append(dict(**tag, n_orders=len(group),
                                **{k:mean(r[k] for r in group) for k in metrics+costs}))

    decisions = {}
    for candidate in candidates:
        by_model = {}
        for row in summary:
            if row["candidate"] != candidate or row["control"] != "endpoint":
                continue
            delta = {k:row[k] for k in metrics}
            # Tolerance only for floating point ties at the pre-specified thresholds.
            gates = dict(old_higher=delta["old"] > 1.e-10, last_not_lower=delta["last"] >= -1.e-10,
                         learn_within_one=delta["learn"] >= -1.-1.e-10)
            by_model[row["model"]] = dict(delta=delta, gates=gates, practical=all(gates.values()))
        assert set(by_model) == set(plan["models"])
        decisions[candidate] = dict(primary=candidate == plan["primary"], by_model=by_model,
                                    both_pass=all(r["practical"] for r in by_model.values()))
    verdict = dict(primary=plan["primary"], control="endpoint", development_only=True,
                   seeds=plan["seeds"], orders=plan["orders"], n_runs=len(runs),
                   total_steps=18720, device=runs[0]["device"],
                   primary_pass=decisions[plan["primary"]]["both_pass"], candidates=decisions)
    verdict["original_primary_valid"]=False
    verdict["primary_reference"]="realized diagnostic only"
    return averages, pairs, summary, verdict


def main():
    plan = json.loads((here/"plan.json").read_text())
    validate_plan(plan)
    runs, cells, checks = read_all(plan)
    averages, pairs, summary, verdict = compare(plan, runs)
    report = json.dumps(verdict, indent=2, allow_nan=False) + "\n"
    for name, data in (("runs", runs), ("cells", cells), ("checks", checks),
                       ("averages", averages), ("pairs", pairs), ("summary", summary)):
        tmp = out/f"{name}.csv.part"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        tmp.replace(out/f"{name}.csv")
    tmp = out/"decision.json.part"
    tmp.write_text(report)
    tmp.replace(out/"decision.json")
    print("Primary screen passed:", verdict["primary_pass"])


if __name__ == "__main__":
    main()
