"""Validate exact replay, then compare fixed readouts on the development split."""
from pathlib import Path
import csv
import json
from statistics import mean, pstdev

here = Path(__file__).resolve().parent
prior = here.parent / "matrix_velocity_v175"
out = here / "results"
views = ("actual", "time", "logits", "matrix")
fields = ("correct", "within", "cross")
fractions = ("changing", "never", "correct_all", "lost", "lost_cross", "fixed_cross")


def read(file):
    return json.loads(file.read_text())


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def checked_triplet(values):
    hit, within, cross = values
    assert 0 <= hit <= within <= 1000 and within - hit == cross
    return tuple(values)


def ratios(a):
    return [(q["step"], q["old_samples"]) for q in a["observations"]]


def scan(seed, i, ref_id, steps, changes, grouped):
    x = read(out / f"run-{i}.json")
    y = read(prior / "results" / f"run-{ref_id}.json")
    assert x["job"] == y["job"] == [1, 3, 0, seed, 1]
    assert x["info"] == y["info"] and x["rule"] == y["rule"] == "rms"
    assert x["gpu"] == 5 and len(x["stages"]) == 5
    grid = {name: {} for name in views}
    for t, (s, ref) in enumerate(zip(x["stages"], y["stages"], strict=True), 1):
        assert t == s["stage"] and s["steps"] == s["selected_step"] == 1420
        assert all(s[k] == ref[k] for k in ("epochs", "lr", "replayed", "stored_groups", "grid"))
        assert ratios(s) == ratios(ref) and s["checks"]["momentum_bytes"] == 0
        assert len(s["grid"]) == t
        for j, (z, b) in enumerate(zip(s["terminal"], s["grid"], strict=True), 1):
            tag = dict(seed=seed, stage=t, task=j)
            assert z["task"] == b["task"] == j and b["n"] == 1000
            path = list(zip(*(z[k] for k in fields), strict=True))
            assert len(path) == 32 and path[-1] == (b["hits"], b["within"], b["cross"])
            for step, item in enumerate(path, 1389):
                steps.append(dict(**tag, step=step, **dict(zip(fields, checked_triplet(item)))))
            assert z["never"] + z["changing"] + z["correct_all"] == 1000
            assert z["never"] + z["lost"] == 1000 - b["hits"]
            assert 0 <= z["lost_cross"] <= z["lost"] <= z["changing"]
            assert 0 <= z["fixed_cross"] <= z["never"]
            assert z["fixed_cross"] + z["lost_cross"] <= b["cross"]
            assert z["correct_all"] <= min(z["correct"]) <= max(z["correct"]) <= 1000 - z["never"]
            changes.append(dict(**tag, n=1000, errors=1000-b["hits"], cross=b["cross"],
                                **{k: z[k] for k in fractions}, sd_pp=pstdev(z["correct"])/10))
            for name, vector in [("actual", path[-1]), ("time", tuple(mean(z[k]) for k in fields)),
                                 ("logits", z["logits"]), ("matrix", z["matrix"])]:
                p = dict(zip(fields, [v / 10 for v in checked_triplet(vector)]))
                grid[name][t, j] = p
                grouped.append(dict(**tag, view=name, **p))
    return grid


def scores(block):
    def at(t, j, f="correct"):
        return block[t, j][f]
    def diag(f):
        return mean(at(j, j, f) for j in range(1, 6))
    def old(f):
        return mean(at(5, j, f) for j in range(1, 5))
    af = mean(max(at(t, j) for t in range(j, 6))-at(5, j) for j in range(1, 5))
    return dict(ap=mean(at(5, j) for j in range(1, 6)), old=old("correct"), af=af,
                learn=diag("correct"), last=at(5, 5), learn_within=diag("within"),
                learn_cross=diag("cross"), old_within=old("within"), old_cross=old("cross"))


def pooled(changes):
    slices = {
        "learn": lambda z: z["task"] == z["stage"],
        "old": lambda z: z["stage"] == 5 and z["task"] < 5,
        "last": lambda z: z["stage"] == z["task"] == 5,
    }
    for name, take in slices.items():
        rows = [r for r in changes if take(r)]
        counts = {k: sum(r[k] for r in rows) for k in ("n", "errors", "cross", *fractions)}
        def rate(a, b):
            return 100 * counts[a] / counts[b] if counts[b] else None
        yield dict(scope=name, **counts, lost_pct=rate("lost", "errors"),
                   lost_cross_pct=rate("lost_cross", "cross"), fixed_cross_pct=rate("fixed_cross", "cross"),
                   mean_sd_pp=mean(r["sd_pp"] for r in rows))


def analyze():
    config = read(here / "plan.json")
    old_plan = read(prior / "plan.json")
    assert config["frozen"] and config["window"] == 32
    assert config["jobs"] == [[73101, "rms"], [73102, "rms"]]
    runs, steps, changes, grouped, deltas = [], [], [], [], []
    for i, job in enumerate(config["jobs"]):
        seed, _ = job
        grid = scan(seed, i, old_plan["jobs"].index(job), steps, changes, grouped)
        actual = scores(grid["actual"])
        for view in views:
            m = scores(grid[view])
            runs.append(dict(seed=seed, view=view, **m))
            if view != "actual":
                deltas.append(dict(seed=seed, view=view, **{k: v-actual[k] for k, v in m.items()}))
    assert len(steps) == 960 and len(changes) == 30 and len(grouped) == 120
    summary = [dict(view=v, **{k: mean(x[k] for x in runs if x["view"] == v) for k in actual})
               for v in views]
    primary = [x for x in deltas if x["view"] == "matrix"]
    diff = {k: round(mean(x[k] for x in primary), 7) for k in actual}
    checks = dict(positive_each=all(x["learn"] > 0 for x in primary),
                  mean_learn=diff["learn"] >= 1, old=diff["old"] >= -1, last=diff["last"] >= -1)
    result = dict(passed=all(checks.values()), tests=checks, matrix_minus_actual=diff,
                  seeds=2, updates=14200, matched_endpoints=len(changes), window_cells=len(steps))
    for name, data in (("runs", runs), ("summary", summary), ("contrasts", deltas), ("tasks", grouped),
                       ("window", steps), ("changes", changes), ("pooled", list(pooled(changes)))):
        save(name, data)
    (out / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
    print((out / "summary.csv").read_text(), (out / "pooled.csv").read_text(), sep="\n")


if __name__ == "__main__":
    analyze()
