"""Separate own-surface acquisition from later change, using the same evaluation runs."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
short = here.parent / "matrix_policy_repeat_v353" / "results"
long = here.parent / "matrix_policy_horizon_v354" / "results"
rules = ("tuned", "free", "full", "within", "endpoint", "turn")


def table(path):
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def index(path):
    rows = table(path / "stages.csv")
    result = {(int(x.get("seed", 0)), x["rule"], int(x["stage"])): x for x in rows}
    assert len(rows) == len(result)
    return result


def close(a, b):
    assert isclose(a, b, abs_tol=1e-6), (a, b)


def compare(data, seed, n, rule, scope):
    def metrics(method):
        seq = [data[seed, method, t] for t in range(1, n + 1)]
        last = seq[-1]
        old_initial = mean(float(r["evaluation"]) for r in seq[:-1])
        old_final = float(last["seen_old"])
        drop = float(last["old_drop"])
        close(old_initial - old_final, drop)
        new = float(last["evaluation"])
        acquisition = mean(float(r["evaluation"]) for r in seq)
        final = float(last["all_surfaces"])
        close(final, (old_final * (n - 1) + new) / n)
        close(final, acquisition - (n - 1) * drop / n)
        return dict(acquisition=acquisition, old_initial=old_initial, old_final=old_final,
                    drop=drop, new=new, final=final)

    a, b = metrics(rule), metrics("tuned")
    delta = {key: a[key] - b[key] for key in a}
    retention = -delta["drop"] * (n - 1) / n
    close(delta["acquisition"] + retention, delta["final"])
    return dict(scope=scope, seed=seed, stages=n, rule=rule, reference="tuned",
                final_delta=delta["final"], acquisition_delta=delta["acquisition"],
                retention_contribution=retention, old_initial_delta=delta["old_initial"],
                old_final_delta=delta["old_final"], drop_delta=delta["drop"],
                new_delta=delta["new"], drop_rule=a["drop"], drop_reference=b["drop"])


def main():
    first, extension = index(short), index(long)
    for key in extension:
        if key[2] <= 3:
            for metric in ("mean", "start", "end", "evaluation", "all_surfaces"):
                close(float(first[key][metric]), float(extension[key][metric]))
    rows = [compare(first, s, 3, rule, "three") for s in (0, 1) for rule in rules[1:]]
    horizon = max(k[2] for k in extension)
    assert horizon > 3
    rows += [compare(extension, 0, n, "full", "extension") for n in range(4, horizon + 1)]
    with (here / "rl_attribution.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["seed"], row["stages"], row["rule"],
              *(round(row[k], 2) for k in ("acquisition_delta", "retention_contribution", "final_delta")))


if __name__ == "__main__":
    main()
