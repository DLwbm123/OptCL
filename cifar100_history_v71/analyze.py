from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
read = lambda p:json.loads(p.read_text())
result = {}
for name in ("history","free"):
    data = read(root/"results"/f"316100-{name}.json")
    logs = [r for s in data["stages"][1:] for r in s["checks"]]
    assert len(logs)==135 and max(r["kkt"] for r in logs)<1.e-6
    assert all(r["loss"]<=r["base"]+1.e-7 for r in logs)
    v = np.array([r["a"] for r in logs]).reshape(-1,3,2)
    improvement = np.array([(r["base"]-r["loss"])/max(1.e-10,r["base"]) for r in logs])
    gap = v[:,:,0]-v[:,:,1]
    above = int((improvement>1.e-9).sum())
    if name=="history":
        assert gap.min()>=-1.e-9
    result[name] = dict(endpoint=data["endpoints"]["within"],improved=above,
                        decrease=float(np.mean(improvement)),gap=np.mean(gap,axis=0).tolist(),
                        extrapolate=float(np.mean(gap< -1.e-9)),max_kkt=max(r["kkt"] for r in logs),
                        nonlinear=float(np.mean([r["nonlinear"] for r in logs])))
    print(name, {k:v for k,v in result[name].items() if k!="endpoint"})
a = result["history"]["endpoint"]
b = read(root.parent/"cifar100_transport_v62/results/316100-dual.json")["endpoints"]["within"]
ok = (a["acc"]>=b["acc"]+.5 and a["aaa"]>b["aaa"] and result["history"]["improved"]>=68 and
      all(a[key]>=b[key]-1. for key in ("last","plasticity")))
result["qualifies"] = ok
(root/"results/decision.json").write_text(json.dumps(result,indent=2)+"\n")
print("Eligible",ok)
