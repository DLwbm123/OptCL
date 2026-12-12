"""Paired development gates, with scalar offsets granted to both arms."""
import importlib.util
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

source = Path(__file__).resolve().parent.parent / "cifar100_offset_v24/report.py"
spec = importlib.util.spec_from_file_location("offset", source)
offset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offset)


def endpoints(rows):
    return {k: [row["old"], row["new"], mean(r["accuracy"][k]["new"] for r in rows)]
            for k, row in rows[-1]["accuracy"].items()}


def match(y, raw, proposed, target):
    matched = []
    first, second = (offset.curve(y, z)[0] for z in (raw, proposed))
    for step in (-1, 0, 1):
        floor = round(target + step, 1)
        if min(first[-1][2], second[-1][2]) < floor:
            matched.append(dict(floor=floor, diff=None))
            continue
        before = offset.best(first, floor)
        after = offset.best(second, floor)
        matched.append(dict(floor=floor, raw=before, candidate=after, diff=round(after[1] - before[1], 3)))
    return matched


def interval(values):
    mu = mean(values)
    if len(values) == 1:
        return [mu]
    radius = float(t.ppf(.975, len(values) - 1)) * stdev(values) / len(values) ** .5
    return [mu, mu - radius, mu + radius]


def gates(records):
    grouped = {}
    for record in records:
        grouped.setdefault(record["seed"], {})[record["old"]] = record
    assert all(set(g) == {0, 1} for g in grouped.values())
    effect = [interval([mean(r["delta"][i] for r in pair.values()) for pair in grouped.values()])
              for i in range(3)]
    by_order = [mean(pair[i]["delta"][0] for pair in grouped.values()) for i in (0, 1)]
    positive_interval = len(grouped) == 1 or effect[0][1] > 0
    passed = (round(effect[0][0], 8) >= 2 and min(by_order) > 0 and positive_interval
              and min(round(effect[i][0], 8) for i in (1, 2)) >= -1)
    matched = []
    for i in (0, 1):
        same_order = [pair[i]["matched"] for pair in grouped.values()]
        matched.append([mean(column) if None not in column else None
                        for column in zip(*[[point["diff"] for point in row] for row in same_order])])
    fixed_pass = all(x is not None and x > 0 for row in matched for x in row)
    if fixed_pass:
        fixed_pass = round(mean(row[1] for row in matched), 8) >= 2
    return dict(effect=effect, old_by_order=by_order, matched_by_order=matched,
                raw_pass=passed, matched_pass=fixed_pass)
