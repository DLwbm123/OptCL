from pathlib import Path
import json
import math
from statistics import mean

here = Path(__file__).resolve().parent
read = lambda p:json.loads(p.read_text())
ref = read(here.parent/"cifar100_transport_v62/results/316100-dual.json")["endpoints"]["within"]
results = {}
for arm in ("coherent","target","paired"):
    d = read(here/"results"/f"316100-{arm}.json")
    assert d["steps"]==540 and len(d["stages"])==10
    log = [r for row in d["stages"] for r in row["checks"]]
    assert len(log)==150 and max(r["kkt"] for r in log)<1.e-6
    assert all(r["base"]>=r["loss"]-1.e-6 for r in log)
    extra = [row["checks"][-1] for row in d["stages"][1:]]
    if arm=="coherent":
        for r in extra:
            q = r["optimal_on_ray"]
            assert 0.<=r["s"]<=q<=1.
            assert math.isclose(r["curve"]*(q-r["s"])**2,r["risk"]*r["s"]**2,
                                rel_tol=1.e-9,abs_tol=1.e-9)
        print("Antisymmetric fraction",mean(r["discord"] for r in log))
    print(arm, "exposure",mean(r["s"] for r in extra))
    results[arm] = d["endpoints"]["within"]
a = results["coherent"]
ok = (a["acc"]>=ref["acc"]+.5 and a["aaa"]>ref["aaa"] and
      all(a[k]>=ref[k]-1. for k in ("last","plasticity")))
net = all(a[k]>results[rule][k] for k in ("acc","aaa") for rule in ("paired","target"))
print("Eligible over single view",ok,"Mechanism supported",net)
