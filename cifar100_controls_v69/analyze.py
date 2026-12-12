from pathlib import Path
from statistics import mean
import json
import numpy as np

here = Path(__file__).resolve().parent
read = lambda f:json.loads(f.read_text())
dual = read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
profile = read(here.parent/"cifar100_schedule_v52/schedule.json")
locks = np.array(profile[0]+profile[1]*9)
exposure = mean(s["checks"][-1]["s"] for s in dual["stages"][1:])
rates = lambda d:np.array([r["a"] for s in d["stages"] for r in s["checks"]])
ok = True
for arm in ("static","hybrid","offline"):
    data = read(here/"results"/f"316100-{arm}.json")
    ref = rates(dual) if arm=="static" else locks
    np.testing.assert_allclose(rates(data),ref,atol=1.e-8,rtol=0)
    for key,m in data["matrices"].items():
        assert m[0]==dual["matrices"][key][0]
    s = [stage["checks"][-1]["s"] for stage in data["stages"]]
    assert s[0]==0.
    if arm!="hybrid":
        assert all(t==exposure for t in s[1:])
    ok &= all(dual["endpoints"]["within"][k]>data["endpoints"]["within"][k] for k in ("acc","aaa"))
    print(arm,"mean fraction",mean(s[1:]))
print("All strict advantages",ok)
