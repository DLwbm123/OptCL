"""Supplementary only. Combine the 64-step endpoints, never the 421-step branch."""
import csv
from statistics import mean, stdev
from analyze import arms, cfg, evaluate, lib, read, save
from matrix_instruction_retention_v341 import analyze as second
from matrix_instruction_coverage_v337 import analyze as first


def previous():
    for plan in (first.long.cfg, second.new.cfg):
        assert plan["training"] == [8192, 2048]
        for key in ("source", "model", "vision", "optimizer", "annotations", "batch", "lr",
                    "rank", "experts", "alpha", "top_k", "dropout", "aux", "warmup",
                    "micro", "eval_micro", "projector_lr", "grad_clip", "full"):
            assert plan[key] == cfg[key], key
    # Seed 42 has no full initial measurement.
    return {42: [[None, *first.record(r)[2]] for r in arms],
            43: [second.read(r)[2] for r in arms]}


def summary(trajectories):
    rows = []
    for metric, weights in (("old", (0, 1, 0)), ("last", (0, 0, 1)),
                            ("ap", (0, .5, .5)), ("first", (1, 0, 0)), ("drop", (1, -1, 0))):
        subset = {s: pair for s, pair in trajectories.items() if s != 42 or not weights[0]}
        per_arm = [[evaluate([path[i]], [1], weights)["delta"] for path in subset.values()]
                   for i in range(2)]
        gaps = [a-b for a, b in zip(*per_arm, strict=True)]
        k = len(gaps)
        terms = [x for pair in subset.values() for x in pair]
        stats = evaluate(terms, [1/k, -1/k]*k, weights)
        assert abs(stats["delta"]-mean(gaps)) < 1.e-7
        rows.append(dict(metric=metric, seeds=" ".join(map(str, subset)), n=k,
                         history=mean(per_arm[0]), reference=mean(per_arm[1]),
                         positive=sum(g > 1.e-8 for g in gaps), negative=sum(g < -1.e-8 for g in gaps),
                         min_delta=min(gaps), max_delta=max(gaps), seed_sd=stdev(gaps) if k>1 else None,
                         **stats))
    return rows


def verify_previous(trajectories):
    with (second.out/"fixed_trajectories.csv").open() as f:
        for obs, ref in zip(summary(trajectories)[:3], csv.DictReader(f), strict=True):
            assert obs["metric"] == ref["metric"] and obs["images"] == int(ref["images"])
            assert abs(obs["delta"]-float(ref["delta"])) < 1.e-6
            assert abs(obs["conditional_se"]-float(ref["conditional_image_se"])) < 1.e-6


def main():
    trajectories = previous()
    verify_previous(trajectories)
    trajectories[44] = [read(i, [], [], [])[1][0] for i in range(2)]
    rows = summary(trajectories)
    with (lib.out/"scores.csv").open() as f:
        current = [row for row in csv.DictReader(f) if row["steps"] == "64"]
    for k, row in enumerate(summary({44: trajectories[44]})):
        for s, arm in enumerate(arms):
            assert current[s]["rule"] == arm
            assert abs(float(current[s][row["metric"]])-row[arm]) < 1.e-5
        assert rows[k]["n"] == (3 if k<3 else 2)
    save("short_summary.csv", rows)
    for row in rows:
        print(row["metric"], row["n"], round(row["delta"], 4), round(row["conditional_se"], 4))


if __name__ == "__main__":
    main()
