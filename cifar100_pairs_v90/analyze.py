from pathlib import Path
from statistics import mean
import json
import sys
here=Path(__file__).resolve().parent
out=here/"results"
sys.path.insert(0,str(here.parent/"response_optimizer"))
from statistics_tools import recalculate
read=lambda p:json.loads(p.read_text())
r=read(out/"316100-dual.json")
ref=read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
bounds=read(here.parent/"cifar100_conflicts_v85/results/bounds.json")
m=r["matrices"]
assert r["split"]=="development" and m["original"]==ref["matrices"]["within"]
assert m["raw"]==ref["matrices"]["raw"]
s=[v["stats"] for v in r["stages"][1:]]
for a,b in zip(s,bounds["within"]):
    assert a["counts"]["original"]["obstruction"]==b["obstruction"]
    assert a["graph"]<=min(a["uniform"],a["before"])+1.e-8
for k in ("graph","uniform","bias","direction"):
    for ra,rb in zip(m["original"],m[k]):
        assert all(u["within"]==v["within"] for u,v in zip(ra,rb))
metrics={k:recalculate(v) for k,v in m.items()}
a,b=metrics["graph"],metrics["original"]
d={k:a[k]-b[k] for k in a}
accuracy=d["acc"]>=.5 and d["aaa"]>0 and min(d["last"],d["plasticity"])>=-1.
learning=d["last"]>=2 and d["plasticity"]>=.5 and min(d["acc"],d["aaa"])>=-.3
edges=all(a[k]>metrics[q][k] for k in ("acc","aaa") for q in ("bias","uniform"))
data=dict(accuracy=accuracy,learning=learning,edges=edges,qualifies=accuracy or learning,
          delta=d,ratio=mean(x["graph"]/x["before"] for x in s),
          top_residual=max(max(v[k] for k in ("rhs","bias_err","stationary")) for v in s),
          ms=1000*mean(v["solve_s"] for v in s),obstructions={k:v["obstruction"] for k,v in s[-1]["counts"].items()})
print(data)
(out/"decision.json").write_text(json.dumps(data,indent=2)+"\n")
