"""Exploratory readout of within-window co-movement, with no step selection."""
import csv
from pathlib import Path
from statistics import correlation, mean, median, pstdev

here = Path(__file__).resolve().parent
out = here/"results"
previous = here.parent/"matrix_endpoint_v178"/"results"


def differences(v):
    return [b-a for a, b in zip(v, v[1:])]


def analyze():
    with (previous/"window.csv").open() as f:
        rows = [{k: int(x) for k, x in z.items()} for z in csv.DictReader(f)]
    result = []
    for seed in (73101, 73102):
        for t in range(2, 6):
            groups = [[z for z in rows if z["seed"] == seed and z["stage"] == t and z["task"] == j]
                      for j in range(1, t+1)]
            assert all([z["step"] for z in line] == list(range(1389, 1421)) for line in groups)
            for metric in ("correct", "within", "cross"):
                now = [z[metric]/10 for z in groups[-1]]
                old = [mean(z[metric]/10 for z in line) for line in zip(*groups[:-1], strict=True)]
                for kind, f in [("levels", lambda x: x), ("changes", differences)]:
                    a, b = f(now), f(old)
                    result.append(dict(seed=seed, stage=t, metric=metric, statistic=kind, n=len(a),
                                       rho=round(correlation(a, b), 7), sd_now=round(pstdev(a), 7),
                                       sd_old=round(pstdev(b), 7)))
    with (out/"timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for k in ("levels", "changes"):
        for m in ("correct", "within", "cross"):
            r = [a["rho"] for a in result if (a["statistic"], a["metric"]) == (k, m)]
            print(k, m, sum(x < 0 for x in r), round(median(r), 4), min(r), max(r))


if __name__ == "__main__":
    analyze()
