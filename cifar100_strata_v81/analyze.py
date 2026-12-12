from pathlib import Path
from statistics import mean
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"response_optimizer"))
from statistics_tools import recalculate
read=lambda p:json.loads(p.read_text())
ref=read(here.parent/"cifar100_transport_v62/results/316100-dual.json")
stats={}
for arm in ("strata","pooled","line"):
    d=read(here/"results"/f"316100-{arm}.json")
    assert d["split"]=="development"
    assert all(row[0]==ref["matrices"][h][0] for h,row in d["matrices"].items())
    logs=[r for s in d["stages"][1:] for r in s["checks"]]
    assert len(logs)==135
    valid=[x for x in logs if not x["weak"]]
    assert valid and max(r["gap"] for r in valid)<1.e-6
    if arm!="pooled":
        assert max(r["worst"] for r in valid)<.381968
    info=dict(count=len(valid),max_gap=max(r["gap"] for r in valid),
              avg_prior=mean(r["prior"] for r in valid),avg_worst=mean(r["worst"] for r in valid),
              max_worst=max(r["worst"] for r in valid),above=sum(r["worst"]>.381968 for r in valid),
              improved=sum(r["worst"]<r["prior"]-1.e-6 for r in valid),
              gain_over_line=mean(r["fraction"]**2-r["worst"] for r in valid))
    print(arm,info)
    stats[arm]=dict(info,metrics=recalculate(d["matrices"]["within"]))
a,b=stats["strata"]["metrics"],ref["endpoints"]["within"]
accuracy=(a["acc"]>=b["acc"]+.5 and a["aaa"]>b["aaa"] and
          all(a[k]>=b[k]-1. for k in ("plasticity","last")))
learning=(a["last"]>=b["last"]+2. and a["plasticity"]>=b["plasticity"]+.5 and
          all(a[k]>=b[k]-.3 for k in ("acc","aaa")))
net=all(a[k]>stats[r]["metrics"][k] for k in ("acc","aaa") for r in ("pooled","line"))
stats.update(accuracy=accuracy,learning=learning,net=net,
             qualifies=bool((accuracy or learning) and stats["strata"]["improved"]>=68))
(here/"results/decision.json").write_text(json.dumps(stats,indent=2)+"\n")
print("Eligible",stats["qualifies"],"Stratification improves both",net)
