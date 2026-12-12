from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
read = lambda name: json.loads((root/"results"/("316100-"+name+".json")).read_text())
dual,frame,total,still = [read(name) for name in ("dual","frame","total","still")]
ref = json.loads((root.parent/"cifar100_transport_v62/results/316100-dual.json").read_text())
assert all(dual["matrices"][h]==ref["matrices"][h] for h in ("unit","whole","within","raw"))
assert still["matrices"]["whole"]==still["matrices"]["split"]
for row in (frame,total,still):
    records = [r for stage in row["stages"][1:] for r in stage["checks"]]
    maximum = max(c["sylvester"] for c in records)
    assert len(records)==135 and maximum<1.e-8
    print(row["arm"], maximum, "motion ratio",np.mean([c["remainder"] for c in records]))
values = lambda r:np.array([c["a"] for stage in r["stages"] for c in stage["checks"]])
np.testing.assert_allclose(values(frame),values(still),rtol=0.,atol=1.e-8)
a = frame["endpoints"]["within"]
b = dual["endpoints"]["within"]
c = json.loads((root.parent/"cifar100_dual_v58/results/316100-stable.json").read_text())["endpoints"]["unit"]
ok = all(a[k]>b[k] and a[k]>=c[k]-1. for k in ("acc","aaa")) and a["old"]>=17.87
ok &= all(a[k]>=b[k]-1. for k in ("plasticity","last"))
ok &= a["plasticity"]>=74.58 and a["last"]>=c["last"]+4.-1.e-8
print("Pass",ok)
