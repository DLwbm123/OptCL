"""Post-screen view of the diagonal, without tuning or new training."""
import csv
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
cfg=json.loads((root/"lock.json").read_text())
path=root/"results"
rows=[]
for setting in ("vision","language"):
    for arm in cfg["arms"]+(cfg["rank_control"] if setting=="language" else cfg["anchors"]):
        values=[]
        for order,seed in cfg["pairs"]:
            rec=json.loads((path/f"{setting}-{seed}-{arm}.json").read_text())
            assert rec["arm"]==arm and rec["order"]==order and rec["seed"]==seed
            assert rec["split"]=="development" and len(rec["stages"])==10
            diag=[t[-1]["seen"] for t in rec["matrices"]["raw"]]
            assert len(diag)==10 and abs(mean(diag)-rec["endpoints"]["raw"]["plasticity"])<1.e-8
            values.append(diag)
        x=[mean(t) for t in zip(*values)]
        rows.append([setting,arm,*x,mean(x[1:])])
with (path/"diagonal.csv").open("w",newline="") as f:
    out=csv.writer(f,lineterminator="\n")
    out.writerow(["model","arm",*[f"T{k+1}" for k in range(10)],"T2_T10_mean"])
    out.writerows(rows)
