"""Check the reimplementation on every cell of the original trajectory."""
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
a = json.loads((here.parent/"cifar100_innovation_v39/results/316100-adaptive.json").read_text())
b = json.loads((here/"results/316100-epoch.json").read_text())
for head in ("raw", "unit"):
    x, y = (d["matrices"][head] for d in (a,b))
    print(head, sum(l==r for row, row2 in zip(x,y) for l,r in zip(row,row2)), "/55")
    assert x==y
for arm in ("epoch", "scaled", "naive"):
    state = json.loads((here/f"results/316100-{arm}.json").read_text())
    checks = [c for r in state["stages"] for c in r["checks"]]
    print(arm, len(checks), {k:round(mean(c[k] for c in checks),4) for k in ("a","nonlinear","fit")})
