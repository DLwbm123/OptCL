from pathlib import Path
import json
import math
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"
read = lambda p:json.loads(p.read_text())
ref = read(next(here.parent.glob("*v40/results/316100-memory.json")))
stable = read(out/"316100-stable.json")
for head in ("unit","raw"):
    assert stable["matrices"][head]==ref["matrices"][head]
print("Matched 110/110 accuracy cells")
rows = [s["checks"][-1] for s in stable["stages"][1:]]
for r in rows:
    assert math.isclose(r["A"]*(1-r["s"])**2,r["B"]*r["s"]**2,rel_tol=1.e-9,abs_tol=1.e-9)
s = [r["s"] for r in rows]
print("Exposures", [round(i,4) for i in s], "mean",mean(s))
a = read(out/"316100-dual.json")["endpoints"]["unit"]
b = stable["endpoints"]["unit"]
print("Pass",a["acc"]>=b["acc"]-1 and a["aaa"]>=b["aaa"]-1 and a["old"]>=17.87
      and a["plasticity"]>=74.58 and a["last"]>=max(53.8,b["last"]+4.-1.e-8))
