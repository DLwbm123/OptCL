from pathlib import Path
import json

folder = Path(__file__).resolve().parent
load = lambda f: json.loads(f.read_text())
a = load(folder.parent/"cifar100_orders_v44/results/316100-block.json")
b = load(folder/"results/316100-stream.json")
full = load(folder.parent/"cifar100_panel_v47/results/316100-full.json")
for h in ("raw","unit"):
    x,y = a["matrices"][h], b["matrices"][h]
    print(h,sum(v==w for r,q in zip(x,y) for v,w in zip(r,q)),"/55")
    assert x==y

coeff = lambda s: [v for c in s["stages"] for t in c["checks"] for v in t["a"]]
assert len(coeff(a))==len(coeff(b))==450
err = max(abs(x-y) for x,y in zip(coeff(a),coeff(b)))
state = lambda x:max(s["state"]-f["opt"] for s,f in zip(x["stages"],full["stages"]))
assert state(a)==max(s["state"] for s in full["stages"])
print("max coefficient error",err,"controller bytes",state(a),state(b))
print("peak bytes",*[max(z["peak"] for z in x["stages"]) for x in (a,b)])
assert err<1.e-6 and state(b)<state(a)/4
