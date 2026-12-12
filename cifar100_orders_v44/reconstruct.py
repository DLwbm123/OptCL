"""Development reproduction only. Does not open any of the 6 confirmation sequences."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
old = json.loads((root.parent/"cifar100_secant_v40/results/316100-memory.json").read_text())
new = json.loads((root/"results/316100-block.json").read_text())
for name in ("raw", "unit"):
    assert old["matrices"][name]==new["matrices"][name]
    print(name, "55/55 cells match")
checks = lambda x: [c for s in x["stages"] for c in s["checks"]]
err = max(abs(x-y) for r, q in zip(checks(old), checks(new)) for x,y in zip(r["a"], q["a"]))
print("Maximum allocation difference", err)
assert err<1.e-6
