"""Post-hoc acquisition and budget summaries from the frozen study, with no model selection."""
from pathlib import Path
from statistics import mean
import csv
import json
import sys

dest = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(dest.parents[1]))
from matrix_external_v381.analyze import dump


def main():
    with (dest / "domains.csv").open() as f:
        data = list(csv.DictReader(f))
    rows = []
    for method in sorted({t["rule"] for t in data}):
        group = [t for t in data if t["rule"] == method]
        assert len(group) == 24
        def learning(j):
            return mean(float(t["learn"]) for t in group if int(t["position"]) == j)
        first = [learning(j) for j in (1,2,3,4)]
        rows.append(dict(rule=method, first=first[0], second=first[1], third=first[2],
                         fourth=first[3], later=mean(first[1:])))
    dump(dest/"acquisition.csv", rows)
    budgets = []
    for f in sorted(dest.glob("run-*.json")):
        row = json.loads(f.read_text())
        if row["rule"] != "stable":
            continue
        o, s = row["job"][2:4]
        t = row["stages"]
        ratios = [z["drift_sq"]/z["drift_budget_sq"] for z in t[1:]]
        budgets.append(dict(order=o, seed=s, first_domain=row["info"]["sequence"][0],
                            budget=t[-1]["drift_budget_sq"], calibration_steps=t[0]["calibration_steps"],
                            ratio2=ratios[0], ratio3=ratios[1], ratio4=ratios[2],
                            lambda2=t[1]["dual_lambda"], lambda3=t[2]["dual_lambda"],
                            lambda4=t[3]["dual_lambda"]))
    assert len(budgets) == 6
    dump(dest/"budgets.csv", sorted(budgets, key=lambda q: (q["order"], q["seed"])))


if __name__ == "__main__":
    main()
