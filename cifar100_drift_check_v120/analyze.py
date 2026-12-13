"""After all diagnostic runs, require reproduction of the original paired scores."""
from pathlib import Path
import csv
import math
from statistics import mean
import json
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"response_optimizer"))
from statistics_tools import recalculate
refroot=root.parent/"cifar100_deploy_v112"/"results"


def get(path):
    return json.loads(path.read_text())


def near(x,y):
    assert abs(x-y)<1.e-8,(x,y)


def audit(folder,cfg):
    assert cfg==get(folder/"lock.json")
    assert cfg["frozen"] and cfg["pairs"]==get(refroot/"lock.json")["pairs"]
    assert {p.name for p in folder.glob("??????-*.json")}=={f"{s}-joint.json" for _,s in cfg["pairs"]}
    results=[]
    for order,seed in cfg["pairs"]:
        f=f"{seed}-joint.json"
        item=get(folder/f)
        ref=get(refroot/f)
        base=get(refroot/f"{seed}-dual.json")
        assert len(item["stages"])==10 and item["order"]==order and item["seed"]==seed
        assert item["split"]=="development" and item["arm"]=="joint"
        assert item["matrices"]==ref["matrices"] and item["classes"]==ref["classes"]
        for h,m in item["matrices"].items():
            stats=recalculate(m)
            for k,v in item["endpoints"][h].items():
                near(stats[k],v)
        for t,stage in enumerate(item["stages"]):
            assert len(stage["checks"])==15
            for a,b in zip(stage["checks"],ref["stages"][t]["checks"]):
                assert {k:v for k,v in a.items() if k!="diagnostic"}==b
            if not t:
                continue
            last=stage["checks"][-1]
            rec=last["diagnostic"]
            cells=rec["cells"]
            for k,r in [("aa",base),("bb",ref)]:
                near(cells[k]["accuracy"],mean(v["seen"] for v in r["matrices"]["within"][t][:-1]))
            for name,key in (("before","stored_a"),("after","stored_b")):
                near(last["deploy"][name][0],cells[key]["loss"])
            row=dict(order=order,seed=seed,stage=t+1,**rec["motion"])
            for col,terms in rec["difference"].items():
                near(terms["total"],terms["head"]+terms["feature"])
                near(terms["total"],cells["bb"][col]-cells["aa"][col])
                for j,val in terms.items():
                    row[col+"_"+j]=val
                for tag in ("predicted","without_mean","without_estimate"):
                    row[tag+"_"+col]=cells[tag][col]-cells["aa"][col]
            for tag in ("stored","entry","moved","shift"):
                row[tag+"_loss"]=cells[tag+"_b"]["loss"]-cells[tag+"_a"]["loss"]
            for tag in ("entry","moved"):
                row[tag+"_accuracy"]=cells[tag+"_b"]["accuracy"]-cells[tag+"_a"]["accuracy"]
            row["history_gap"]=row["entry_loss"]-row["stored_loss"]
            row["drift_gap"]=row["loss_total"]-row["entry_loss"]
            targets=("accuracy_total","accuracy_head","accuracy_feature","loss_total","stored_loss",
                     "shift_loss","drift_gap","history_gap")
            assert all(math.isfinite(row[k]) for k in targets)
            results.append(row)
    return results


def aggregate(rows):
    def err(q):
        return mean(abs(x[q]-x["loss_total"]) for x in rows)
    def signs(q):
        return sum(x[q]*x["loss_total"]>0 for x in rows)
    def pos(q):
        return sum(x[q]>1.e-9 for x in rows)
    drift=sum(x["actual_energy"] for x in rows)
    return dict(n=len(rows),actual_rises=pos("loss_total"),stored_rises=pos("stored_loss"),
                shifted_rises=pos("shift_loss"),entry_rises=pos("entry_loss"),
                aligned=signs("shift_loss"),original=signs("stored_loss"),
                mae=err("shift_loss"),mae_ref=err("stored_loss"),
                feature_worse=sum(q["accuracy_feature"]<0 for q in rows),
                harmful_center=sum(q["without_mean_accuracy"]>q["accuracy_total"] for q in rows),
                shift_ratio=sum(x["difference_energy"] for x in rows)/drift if drift else None,
                gain_if_removed=mean(x["without_mean_accuracy"]-x["accuracy_total"] for x in rows),
                estimate_gain=mean(x["without_estimate_accuracy"]-x["accuracy_total"] for x in rows))


def main():
    d=root/"results"
    cfg=get(root/"lock.json")
    rows=audit(d,cfg)
    assert len(rows)==cfg["points"]
    stats=aggregate(rows)
    local={str(o):aggregate([x for x in rows if x["order"]==o]) for o,_ in cfg["pairs"]}
    n=cfg["minimum_signs"]
    obstruction=stats["actual_rises"]>=n and stats["stored_rises"]==0
    predictive=(stats["aligned"]>=n and stats["mae"]<stats["mae_ref"] and
                all(u["aligned"]>u["original"] for u in local.values()))
    signal=(stats["feature_worse"]>=n and stats["harmful_center"]>=n and stats["estimate_gain"]>0 and
            stats["shift_ratio"] is not None and stats["shift_ratio"]<1)
    summary={k:mean(r[k] for r in rows) for k in rows[0] if k not in ("seed","order","stage")}
    decision=dict(different_loss=obstruction,predictive=predictive,observable=signal,
                  qualifies=obstruction and predictive and signal,stats=stats,by_order=local,mean=summary)
    (d/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    with (d/"effects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    main()
