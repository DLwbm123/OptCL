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
m=r["matrices"]
assert r["split"]=="development" and m["ordinary"]==ref["matrices"]["within"]
assert m["raw"]==ref["matrices"]["raw"]
assert all(m[k][:2]==m["ordinary"][:2] for k in ("lag","center","whole"))
metrics={k:recalculate(v) for k,v in m.items()}
stats=[s["stats"] for s in r["stages"][2:]]
assert len(stats)==8
errors={k:mean(s["probe"][k] for s in stats) for k in stats[0]["probe"]}
wins={k:sum(s["probe"][k]<s["probe"]["ordinary"] for s in stats) for k in errors}
a,b=metrics["lag"],metrics["ordinary"]
d={k:a[k]-b[k] for k in a}
accuracy=d["acc"]>=.5 and d["aaa"]>0 and min(d["last"],d["plasticity"])>=-1.
learning=d["last"]>=2 and d["plasticity"]>=.5 and min(d["acc"],d["aaa"])>=-.3
motion=errors["lag"]<errors["whole"] and wins["lag"]>=6
data=dict(accuracy=accuracy,learning=learning,motion=motion,qualifies=motion and (accuracy or learning),
          delta=d,errors=errors,wins=wins,extra_s=sum(v["extra_s"] for v in stats),
          bytes=max(v["lag_bytes"] for v in stats))
print(data)
(out/"decision.json").write_text(json.dumps(data,indent=2)+"\n")
