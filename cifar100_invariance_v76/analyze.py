from pathlib import Path
from statistics import mean
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"response_optimizer"))
from statistics_tools import recalculate
read=lambda p:json.loads(p.read_text())
d=read(here/"results/316100-dual.json")
ref=read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
assert d["matrices"]["raw"]==ref["matrices"]["raw"]
assert d["matrices"]["ordinary"]==ref["matrices"]["within"]
logs=[v["stats"] for v in d["stages"][1:]]
assert len(logs)==9
eps=1.e-7
for r in logs:
    assert r["protect"]["rank"]==r["random"]["rank"]
    assert r["ordinary"]["ratio"]<=r["columns"]["ratio"]+eps
    assert r["columns"]["ratio"]<=r["protect"]["ratio"]+eps
    assert r["ordinary"]["ratio"]<=r["random"]["ratio"]+eps
    for k in ("protect","permanent","carry"):
        assert r[k]["centroid"]<1.e-8 and r[k]["new_rows"]<1.e-8
    assert r["probe"]["certified"]<=r["probe"]["retained"]<=r["probe"]["initial"]
sums={k:sum(r["probe"][k] for r in logs) for k in logs[0]["probe"]}
metrics={k:recalculate(v) for k,v in d["matrices"].items()}
detail={}
for k in ("ordinary","protect","random","columns","permanent","carry"):
    detail[k]=dict(rank=max(r[k]["rank"] for r in logs),fit=mean(r[k]["ratio"] for r in logs),
                   centroid=max(r[k]["centroid"] for r in logs),rows=max(r[k]["new_rows"] for r in logs))
a,b=metrics["protect"],metrics["ordinary"]
gate=(a["last"]>=b["last"]+1. and a["plasticity"]>b["plasticity"] and
      all(a[k]>=b[k]-.5 for k in ("acc","aaa","old")))
net=all(a[k]>metrics["random"][k] for k in ("plasticity","last"))
out=dict(gate=gate,net=net,metrics=metrics,probe=sums,checks=detail)
(here/"results/decision.json").write_text(json.dumps(out,indent=2)+"\n")
print("Checks",sums,detail["protect"],"Eligible",gate,"Above random",net)
