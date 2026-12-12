from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
read = lambda path:json.loads(path.read_text())
ref = read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
results = {}
for arm in ("prior","matchednorm","keeprows"):
    d = read(here/"results"/f"316100-{arm}.json")
    logs = [r for s in d["stages"] for r in s["checks"]]
    assert len(logs)==150 and max(r["kkt"] for r in logs)<1.e-6
    assert min(r["relative_gain"] for r in logs)>=-1.e-7
    assert max(r["excess_error"] for r in logs)<1.e-8
    if arm=="matchednorm":
        assert max(abs(r["ratio"]-1.) for r in logs)<1.e-8
    info = {k:float(np.mean([r[k] for r in logs])) for k in
            ("relative_gain","before","objective","fit","ridge_fit","ratio")}
    info["law"] = max(r["excess_error"] for r in logs)
    info.update({h:d["endpoints"][h] for h in ("within","raw")})
    results[arm] = info
    print(arm,info)

a,b = results["prior"]["within"],ref["endpoints"]["within"]
results["qualifies"] = (a["acc"]>=b["acc"]+.5 and a["aaa"]>b["aaa"] and
                        all(a[k]>=b[k]-1. for k in ("last","plasticity")) and
                        results["prior"]["raw"]["acc"]>ref["endpoints"]["raw"]["acc"])
results["net"] = all(a[k]>results[c]["within"][k] for k in ("acc","aaa") for c in ("matchednorm","keeprows"))
(here/"results/decision.json").write_text(json.dumps(results,indent=2)+"\n")
print("Eligible",results["qualifies"],"Full correction wins",results["net"])
