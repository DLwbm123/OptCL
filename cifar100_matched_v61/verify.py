from pathlib import Path
import json
folder = Path(__file__).resolve().parent
a = json.loads((folder/"results/316100-lifted.json").read_text())
b = json.loads((folder/"results/316100-fogo.json").read_text())
assert a["classes"]==b["classes"] and a["steps"]==b["steps"]==540
assert a["split"]==b["split"]=="development"
assert all(s["retained"]>0 and len(s["checks"])==15 for s in a["stages"])
assert all(s["retained"]>0 for s in b["stages"])
d = json.loads((folder.parent/"cifar100_repeat_v60/results/repeat.json").read_text())
assert d["old"]==d["current"]==b["matrices"]["raw"][:2]
for h in ("raw","unit"):
    print(h,{k:round(v-b["endpoints"][h][k],3) for k,v in a["endpoints"][h].items()})
u = a["endpoints"]["unit"]
v = b["endpoints"]["unit"]
raw = b["endpoints"]["raw"]
print("Pass",all(u[k]>v[k] for k in ("acc","aaa")) and u["af"]<v["af"] and
      all(u[k]>=raw[k]-1. for k in ("plasticity","last")))
