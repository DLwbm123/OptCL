"""Recompute the six-arm PACS screen from integer counts. Pair within exact jobs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DOMAINS = {"art_painting": (165, 164), "photo": (135, 135),
           "cartoon": (180, 188), "sketch": (300, 313)}
CONTROLS = ("reference", "none", "full", "matched", "boundary")
METRICS = ("ap", "old", "end_loss", "learn", "last", "worst_old", "worst", "af",
           "first", "old_at2", "new_at2", "first_drop", "old_learn",
           "time", "training", "peak_mib")
TAG = ("row", "model", "order", "seed", "rule", "device")
PAIR = ("model", "order", "seed", "candidate", "control", "candidate_row", "control_row")


def score(a):
    """Rows of the lower triangle in percent, read from each completed evaluation."""
    final = a[-1]
    initial = [v[-1] for v in a]
    d = dict(ap=mean(final), old=mean(final[:-1]), learn=mean(initial),
             end_loss=mean(initial[j]-final[j] for j in range(3)),
             last=final[-1], worst_old=min(final[:-1]), worst=min(final),
             af=mean(max(row[j] for row in a[j:])-final[j] for j in range(3)),
             first=final[0], old_at2=a[1][0], new_at2=a[1][1],
             first_drop=a[0][0]-a[1][0], old_learn=mean(initial[:-1]))
    assert abs(d["ap"] - d["learn"] + .75*d["end_loss"]) < 1.e-10
    return d


def read_run(plan, i, data, cells):
    phase, m, order, seed = job = plan["jobs"][i]
    rule = plan["rules"][i]
    model = plan["models"][m]
    assert phase == 4 and order in (2, 3) and m in (0, 1)
    sequence = list(DOMAINS)[::1 if order == 2 else -1]
    assert data["row"] == i and data["job"] == job and data["rule"] == rule
    assert data["version"] == plan["version"] and data["split"] == plan["split"]
    assert data["sequence"] == sequence
    assert (data["model"], data["order"], data["seed"]) == (model, order, seed)
    tag = {key:data[key] for key in TAG}
    stages = data["stages"]
    assert len(stages) == 4 and math.isfinite(data["elapsed"]) and data["elapsed"] > 0
    values = []
    for j, stage in enumerate(stages, 1):
        assert stage["stage"] == j and stage["steps"] == DOMAINS[sequence[j-1]][0]
        assert stage["total"] == [DOMAINS[k][1] for k in sequence[:j]]
        assert all(math.isfinite(stage[k]) and stage[k] >= 0 for k in ("loop", "peak"))
        scores = []
        for t, (h, n) in enumerate(zip(stage["hits"], stage["total"], strict=True), 1):
            assert type(h) is int and type(n) is int and 0 <= h <= n
            scores.append(100*h/n)
            cells.append(dict(**tag, stage=j, task=t, domain=sequence[t-1], hits=h,
                              total=n, percent=scores[-1]))
        values.append(scores)
    return dict(**tag, **score(values), time=data["elapsed"],
                training=sum(s["loop"] for s in stages),
                peak_mib=max(s["peak"] for s in stages)/2**20)


def analyze(plan, partial):
    assert plan["version"] == 361 and plan["split"] == "decision"
    assert plan["models"] == ["cnn", "transformer"]
    groups, cells, runs, pairs = {}, [], [], []
    expected = set(CONTROLS) | {"low"}
    for i, (job, rule) in enumerate(zip(plan["jobs"], plan["rules"], strict=True)):
        arms = groups.setdefault(tuple(job), {})
        assert rule in expected and rule not in arms, (job, rule)
        arms[rule] = None
        path = OUT / f"run-{i}.json"
        if partial and not path.exists():
            continue
        try:
            row = read_run(plan, i, json.loads(path.read_text()), cells)
        except (AssertionError, KeyError, ValueError, TypeError) as error:
            raise ValueError(f"Invalid record {path.name}: {error}") from error
        runs.append(row)
        arms[rule] = row

    assert groups and len(cells) == 10*len(runs)
    for job, arms in groups.items():
        assert set(arms) == expected, job
        for rule, a in arms.items():
            if a is None or rule == "reference":
                continue
            for control in CONTROLS:
                b = arms[control]
                if b is None or rule == control or (rule == "none" and control != "reference"):
                    continue
                pairs.append(dict(model=a["model"], order=a["order"], seed=a["seed"],
                                  candidate=rule, control=control,
                                  candidate_row=a["row"], control_row=b["row"],
                                  **{key:a[key]-b[key] for key in METRICS}))
    return runs, pairs, cells


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true",
                        help="show available results only, without writing any CSVs")
    args = parser.parse_args()
    plan = json.loads((HERE/"plan.json").read_text())
    runs, pairs, cells = analyze(plan, args.partial)
    print(f'{len(runs)}/{len(plan["jobs"])} rows, {len(pairs)} contrasts, {len(cells)} cells')
    for row in runs:
        print(row["model"], row["order"], row["seed"], row["rule"],
              *(f"{k}={row[k]:.3f}" for k in ("ap", "old", "learn", "last", "end_loss")))
    if args.partial:
        return
    for name, rows, fields in (
        ("runs", runs, TAG+METRICS),
        ("pairs", pairs, PAIR+METRICS),
        ("cells", cells, TAG+("stage", "task", "domain", "hits", "total", "percent")),
    ):
        tmp = OUT / f"{name}.csv.part"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(OUT/f"{name}.csv")


if __name__ == "__main__":
    main()
