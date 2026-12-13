"""Post hoc decomposition of the accepted vs unmodified deployment. No model access."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import csv
import math

root=Path(__file__).resolve().parent/"results"
read=lambda name: json.loads((root/name).read_text())
cfg=read("lock.json")
rows=[]
probes={(int(r["seed"]),r["arm"],int(r["task"])):r for r in csv.DictReader((root/"probes.csv").open())}
for order,seed in cfg["pairs"]:
    ref=read(f"{seed}-dual.json")["matrices"]["within"]
    for arm in ("joint","mirror","blind","recent","equal","detached"):
        cur=read(f"{seed}-{arm}.json")["matrices"]["within"]
        for t,(a,b) in enumerate(zip(cur[1:],ref[1:]),2):
            r=probes[seed,arm,t]
            gaps=[]
            for key,ix in (("old",slice(None,-1)),("new",slice(-1,None))):
                gap={k:mean(x[k]-y[k] for x,y in zip(a[ix],b[ix])) for k in ("seen","within","cross")}
                assert math.isclose(gap["seen"],float(r["within_"+key]),abs_tol=1.e-9)
                gaps.append(gap["seen"])
                rows.append(dict(order=order,seed=seed,arm=arm,task=t,group=key,
                                 proxy_drop=float(r[key+"_drop"]),accuracy=gap["seen"],
                                 inside=gap["within"],competition=gap["seen"]-gap["within"],
                                 wrong_group=gap["cross"]))
            assert math.isclose(((t-1)*gaps[0]+gaps[1])/t,float(r["within_ap"]),abs_tol=1.e-9)
assert 2*len(probes)==len(rows)
with (root/"competition.csv").open("w",newline="") as out:
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for arm,group in Counter((q["arm"],q["group"]) for q in rows):
    items=[r for r in rows if r["arm"]==arm and r["group"]==group]
    print(arm, group, len(items), *(f"{k} {mean(r[k] for r in items):+.4f} ({sum(r[k]>1.e-8 for r in items)} positive)"
                               for k in ("accuracy","inside","competition","wrong_group")))
