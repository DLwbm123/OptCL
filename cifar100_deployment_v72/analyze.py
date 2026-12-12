from pathlib import Path
import numpy as np
import json

here = Path(__file__).resolve().parent
read = lambda f:json.loads(f.read_text())
ref = read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
rates = lambda d:np.array([r["a"] for z in d["stages"] for r in z["checks"]])
data = {}
for arm in ("frontier","axes"):
    d = read(here/"results"/f"316100-{arm}.json")
    np.testing.assert_allclose(rates(d),rates(ref),rtol=0,atol=1.e-7)
    assert all(d["matrices"][k][0]==ref["matrices"][k][0] for k in d["matrices"])
    logs = [s["checks"][-1] for s in d["stages"][1:]]
    assert len(logs)==9
    improvements = np.array([1.-r["value"]/max(1.e-20,r["ray_risk"]) for r in logs])
    assert all(r["value"]>=r["lower"]-1.e-7 and r["duality_gap"]<1.e-7 for r in logs)
    assert min(improvements)>=-1.e-8
    data[arm] = dict(endpoint=d["endpoints"]["within"],improved=int(sum(improvements>1.e-6)),
                     mean_gain=improvements.mean(),mean_doses=np.mean([r["doses"] for r in logs],0).tolist(),
                     gap=max(r["duality_gap"] for r in logs))
    print(arm,data[arm])
a = data["frontier"]["endpoint"]
b = ref["endpoints"]["within"]
ok = (a["acc"]>=b["acc"]+.5 and a["aaa"]>b["aaa"] and data["frontier"]["improved"]>=5 and
      all(a[k]>=b[k]-1. for k in ("last","plasticity")))
data["qualifies"] = ok
data["cross"] = all(a[k]>data["axes"]["endpoint"][k] for k in ("acc","aaa"))
(here/"results/decision.json").write_text(json.dumps(data,indent=2)+"\n")
print("Eligible",ok,"Cross terms",data["cross"])
