"""Score matched PACS trajectories. Incomplete and --partial reads never write."""
import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent))
from matrix_continuous_v361.analyze import read_run

RULES = ("none", "carry01", "carry1", "info01", "info1", "reset1", "fresh1")
CONTRASTS = (("info1", "carry1"), ("info1", "reset1"), ("fresh1", "info1"),
             ("info01", "carry01"), ("carry1", "carry01"), ("info1", "info01"),
             ("fresh1", "carry1")) + tuple((r, "none") for r in RULES[1:])
METRICS = ("ap", "old", "last", "learn", "end_loss", "worst_old", "old_learn",
           "time", "training", "peak_mib", "state_mib", "relative_correction", "uphill_fraction")


def collect(plan):
    rows = plan["rows"]
    seeds = plan["seeds"]
    keys = [(r["seed"], r["order"], r["rule"]) for r in rows]
    assert plan["version"] == 363 and plan["split"] == "decision"
    assert len(set(seeds)) == len(seeds) == 2 and len(keys) == 28
    assert set(keys) == set(product(seeds, (2, 3), RULES))
    assert plan["models"][1] == "transformer" and plan["jobs"] == [[4, 1, o, s] for s, o, _ in keys]
    assert plan["rules"] == [r for _, _, r in keys]
    runs = {}
    for i, key in enumerate(keys):
        path = OUT / f"run-{i}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        row = read_run(plan, i, data, [])
        assert data["parameters"] == plan["parameters"] and data["phase"] == 4, i
        active = row["rule"] != "none"
        ticks = list(range(20, 781, 20)) if active else []
        assert [f["tick"] for f in data["filters"]] == ticks, i
        count = 0
        for stage in data["stages"]:
            count += stage["steps"]
            checks = stage["checks"]
            totals = checks["totals"]
            assert checks["tick"] == count and totals["count"] == 52 * count, i
            assert checks["changes"] == (count // 20 if active else 0), i
            assert checks["samples"] == ((count + 9) // 10 if active else 0), i
            assert all(math.isfinite(v) for v in totals.values()), i
        row.update(state_mib=checks["history_bytes"] / 2**20,
                   relative_correction=math.sqrt(totals["correction_sq"] / totals["base_sq"]),
                   uphill_fraction=totals["uphill"] / totals["count"])
        runs[key] = row
    assert len({r["device"] for r in runs.values()}) <= 1
    return seeds, runs


def averages(rows):
    return {m: mean(r[m] for r in rows) for m in METRICS}


def contrast(a, b, seeds, runs):
    # Each seed contributes both orders. Positive end_loss means more forgetting.
    diff = {(s, o): {m: runs[s, o, a][m] - runs[s, o, b][m] for m in METRICS}
            for s, o in product(seeds, (2, 3))}
    row = dict(candidate=a, control=b, **averages(diff.values()))
    for tag, group in [("forward", [diff[s, 2] for s in seeds]),
                       ("reverse", [diff[s, 3] for s in seeds]),
                       *[(f"seed_{s}", [diff[s, 2], diff[s, 3]]) for s in seeds]]:
        for m in ("ap", "old", "last", "learn"):
            row[f"{tag}_{m}"] = mean(r[m] for r in group)
    for m in ("ap", "old", "last", "learn"):
        row[f"{m}_wins_of4"] = sum(r[m] > 0 for r in diff.values())
        row[f"{m}_seed_wins_of2"] = sum(row[f"seed_{s}_{m}"] > 0 for s in seeds)
    row["min_last_delta"] = min(r["last"] for r in diff.values())
    # Exactly the pre-run development criteria; orders share a seed.
    row["passes"] = (row["ap"] > 0 and row["old"] > 0 and row["ap_seed_wins_of2"] == 2
                     and row["last"] >= -1 and row["learn"] >= -1)
    return row


def write(name, rows):
    path = OUT / f"{name}.csv"
    temp = path.with_suffix(".csv.part")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="read only, even if all rows exist")
    args = parser.parse_args()
    seeds, runs = collect(json.loads((HERE / "plan.json").read_text()))
    print(f"{len(runs)}/28 trajectories, {len(runs)*780} steps")
    if len(runs) < 28 or args.partial:
        for r in runs.values():
            print(r["row"], r["seed"], r["order"], r["rule"],
                  *(f"{m}={r[m]:.3f}" for m in METRICS[:5]))
        return
    summary = [dict(rule=r, **averages([runs[s, o, r] for s, o in product(seeds, (2, 3))]))
               for r in RULES]
    pairs = [contrast(a, b, seeds, runs) for a, b in CONTRASTS]
    checks = []
    for r in runs.values():
        if r["rule"] == "none":
            continue
        obj = json.loads((OUT / f"run-{r['row']}.json").read_text())
        fs = obj["filters"]
        # The first refresh has no evidence and the last one is unused.
        assert fs[0]["rank"] == 0 and len(fs[1:-1]) == 37
        t = obj["stages"][-1]["checks"]["totals"]
        checks.append(dict(row=r["row"], rule=r["rule"], seed=r["seed"], order=r["order"],
                           rank=mean(x["rank"] for x in fs[1:-1])/52,
                           mass=mean(x["mass"] for x in fs[1:-1])/52,
                           gram_error=max(x["gram_error"] for x in fs),
                           proposal_share=t["protected_sq"]/t["proposal_sq"],
                           motion_sq=t["motion_sq"], work=t["work"]))
    write("diagnostics", checks)
    write("runs", list(runs.values()))
    write("summary", summary)
    write("pairs", pairs)
    write("additional", [contrast(a,b,seeds,runs) for a,b in [
        ("fresh1","carry01"), ("info1","carry01"), ("fresh1","reset1")]])
    if (OUT/"timing.json").exists():
        timing = json.loads((OUT/"timing.json").read_text())
        assert timing["device"] == next(iter(runs.values()))["device"]
        assert (timing["period"],timing["warm"],timing["steps_per_arm"]) == (20,60,260)
        assert len(timing["blocks"]) == 50
        from statistics import median
        for mode in ["full","isolated"]:
            values = {(r["block"],r["arm"]):r for r in timing["blocks"] if r["mode"]==mode}
            assert len(values) == 25
            for arm in ["adam","none","carry1","info1","fresh1"]:
                rows = [values[i,arm] for i in range(5)]
                assert sorted(r["position"] for r in rows) == list(range(5))
                clock = timing["summary"][mode][arm]
                assert median(r["wall_ms"] for r in rows) == clock["wall_ms"]
                assert median(values[i,arm]["wall_ms"]/values[i,"adam"]["wall_ms"]
                              for i in range(5)) == clock["paired_ratio"]
    for r in summary:
        print(r["rule"], *(f"{m}={r[m]:.3f}" for m in METRICS[:6]))


if __name__ == "__main__":
    main()
