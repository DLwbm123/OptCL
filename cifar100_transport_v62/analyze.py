from pathlib import Path
import json
from statistics import mean

root = Path(__file__).resolve().parent
read = lambda f:json.loads(f.read_text())
for arm in ("stable","dual"):
    name = f"316100-{arm}.json"
    x = read(root/"results"/name)
    ref = read(root.parent/"cifar100_dual_v58/results"/name)
    for key in ("unit","raw"):
        assert x["matrices"][key]==ref["matrices"][key]
    print(arm, "exact 110/110")
for key in ("stable_within","stable_whole","dual_within","dual_whole","local"):
    print(key,mean(r["checks"][-1][key] for r in x["stages"][1:]))
a = x["endpoints"]["within"]
b = x["endpoints"]["unit"]
stable = read(root/"results/316100-stable.json")["endpoints"]["unit"]
ok = all(a[k]>b[k] and a[k]>=stable[k]-1 for k in ("acc","aaa"))
print("Pass",ok and a["last"]>=stable["last"]+4.-1.e-8 and a["plasticity"]>=74.58 and a["old"]>=17.87)
