"""Descriptive check only. Do subsequent domain shifts have identical singular spectra?"""
import csv
import math
from statistics import mean
from analyze import out, read, validate


def changes(a, b):
    # Compare the full displacement within each domain, not the spectrum of the history.
    energy = scale = shape = 0.
    for t in (1, 2, 3):
        def matrices(r):
            return r["stages"][t]["checks"]["allocation"]
        for left, right in zip(matrices(a), matrices(b), strict=True):
            assert (left["rows"], left["cols"]) == (right["rows"], right["cols"])
            x, y = left["singular"], right["singular"]
            n, m = math.hypot(*x), math.hypot(*y)
            energy += n*n
            scale += (n-m)**2
            diff = math.dist(x, y)**2 - (n-m)**2
            assert diff >= -1.e-12
            shape += max(0., diff)
    return dict(relative=math.sqrt((scale+shape)/energy),
                scale=math.sqrt(scale/energy), shape=math.sqrt(shape/energy))


def main():
    p = validate()
    rows = []
    for i, rule in enumerate(p["rules"]):
        b = read(out/f"run-{i}.json")
        if rule == "true":
            a = b
            continue
        assert b["rule"] == rule and a["job"] == b["job"]
        rows.append(dict(model=a["model"], order=a["order"], seed=a["seed"],
                         control=rule, **changes(a,b)))
    with (out/"spectrum.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for model in p["models"]:
        for rule in p["controls"][1:]:
            g = [r for r in rows if r["model"]==model and r["control"]==rule]
            print(model,rule,*[round(mean(x[k] for x in g)*100,3)
                               for k in ("relative","scale","shape")])


if __name__ == "__main__":
    main()
