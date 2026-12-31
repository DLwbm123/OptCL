"""Rebuild the single-stream comparison and verify paired timing blocks locally."""
from pathlib import Path
from statistics import median
import csv
import json
import sys

root = Path(__file__).resolve().parent
out = root / "results"
sys.path.insert(0, str(root.parent))
from matrix_continuous_v361.analyze import score
from matrix_probe_v364.previous import main as previous


def rebuild():
    previous()
    lookup = root.parent/"matrix_window_v363"/"results"
    old = list(csv.DictReader((lookup/"summary.csv").open()))
    for r in csv.DictReader((out/"previous.csv").open()):
        source = next(x for x in old if x["rule"]==r["rule"])
        for name in r.keys()-{"rule","n"}:
            assert abs(float(source[name])-float(r[name]))<1e-9
    rows=[]
    for name,path in [("none",lookup/"run-13.json"),("carry01",lookup/"run-8.json"),
                      ("fresh1",lookup/"run-9.json"),("window",out/"run-0.json")]:
        j=json.loads(path.read_text())
        assert j["seed"]==497103 and j["order"]==3 and j["split"]=="decision" and j["rule"]==name
        assert j["sequence"]==["sketch","cartoon","photo","art_painting"]
        table=[]
        for i,s in enumerate(j["stages"]):
            assert s["total"]==[313,188,135,164][:i+1]
            assert len(s["hits"])==i+1
            table.append([100*h/n for h,n in zip(s["hits"],s["total"])])
        stats=score(table)
        rows.append(dict(rule=name,**stats,photo_initial=table[2][2],photo_final=table[3][2]))
    with (out/"comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sample=json.loads((out/"timing.json").read_text())
    arms=list(sample["state_bytes"])
    assert sample["version"]==364 and sample["period"]==20 and sample["warm"]==60
    assert len(sample["blocks"])==2*len(arms)**2
    for mode in ["full","isolated"]:
        blocks={(b["arm"],b["block"]):b for b in sample["blocks"] if b["mode"]==mode}
        for arm in arms:
            parts=[blocks[arm,i] for i in range(len(arms))]
            assert set(p["position"] for p in parts)==set(range(len(arms)))
            stats=sample["summary"][mode][arm]
            assert median(p["wall_ms"] for p in parts)==stats["wall_ms"]
            assert median(p["wall_ms"]/blocks["adam",i]["wall_ms"] for i,p in enumerate(parts))==stats["paired_ratio"]
    print("AP change",rows[-1]["ap"]-rows[-2]["ap"],"step ratio",sample["summary"]["full"]["window"]["paired_ratio"])


if __name__=="__main__":
    rebuild()
