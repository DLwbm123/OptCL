"""Post-hoc descriptive breakdown only. Read the existing aggregates, never select an action."""
from csv import DictReader, DictWriter
from math import isclose
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent / "results"


def accuracy(row, task):
    within = float(row[task+"_within"])
    seen = float(row[task+"_restricted"])
    full = float(row[task])
    assert 0 <= full <= seen <= within <= 100
    return dict(within=within, cross=seen-within, outside=full-seen, full=full)


def comparison(data, reference, action):
    def diff(i):
        out = {}
        for task in ("old", "new"):
            a, b = (accuracy(data[i, s], task) for s in (action, reference))
            d = {k: a[k]-b[k] for k in a}
            assert isclose(sum(d[k] for k in ("within","cross","outside")), d["full"], abs_tol=1.e-9)
            out.update({task+"_"+k: value for k,value in d.items()})
        return out
    return diff


def run():
    with (root/"paired.csv").open() as handle:
        rows = list(DictReader(handle))
    data = {(r["i"], r["arm"]):r for r in rows}
    anchors = [r for r in rows if r["arm"] == "base"]
    assert len(data) == len(rows) == 63 and len(anchors) == 9
    groups = [("all", "all", anchors)]
    for column in ("kind", "order"):
        for val in sorted({r[column] for r in anchors}):
            group = [r for r in anchors if r[column]==val]
            assert len(group) == 3
            groups.append((column, val, group))
    output = []
    for ref in ("base", "raw"):
        for arm in ("raw", "half", "local", "linear", "reject", "corrected"):
            if arm == ref:
                continue
            effect = comparison(data, ref, arm)
            for group, name, subset in groups:
                changes = [effect(r["i"]) for r in subset]
                avg = {k:mean(v[k] for v in changes) for k in changes[0]}
                better = sum(v["new_full"]>1.e-8 for v in changes)
                worse = sum(v["new_full"]< -1.e-8 for v in changes)
                output.append(dict(reference=ref, arm=arm, group=group, name=name,
                                   n=len(changes), new_better=better, new_worse=worse, **avg))
    with (root/"decomposition.csv").open("w", newline="") as fp:
        writer = DictWriter(fp, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__=="__main__":
    run()
