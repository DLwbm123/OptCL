"""Directions, signed switch overlaps and within-class reflection controls for completed data."""
from pathlib import Path
import csv
import json
import math
from statistics import mean
import sys

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/"response_optimizer"))
from statistics_tools import recalculate
out=here/"results"
prior=root/"cifar100_shift_v121"/"results"
names=("actual","entry","shifted","fixed_A","from_A","true_average","true_by_class",
       "actual_reflection","shifted_reflection")


def read(p):
    return json.loads(p.read_text())


def near(x,y):
    assert abs(x-y)<1.e-8,(x,y)


def audit(cfg):
    assert cfg==read(out/"lock.json") and cfg["frozen"] and cfg["split"]=="development"
    assert cfg["pairs"]==read(prior/"lock.json")["pairs"]
    assert {f.name for f in out.glob("??????-*.json")}=={f"{s}-move.json" for _,s in cfg["pairs"]}
    rows=[]
    for order,seed in cfg["pairs"]:
        record=read(out/f"{seed}-move.json")
        base=read(prior/f"{seed}-dual.json")
        ref=read(prior/f"{seed}-move.json")
        assert record["seed"]==seed and record["order"]==order and record["arm"]=="move"
        assert record["matrices"]==ref["matrices"] and record["classes"]==ref["classes"]==base["classes"]
        assert len(record["stages"])==10 and record["split"]=="development"
        for h,m in record["matrices"].items():
            scores=recalculate(m)
            for key,v in record["endpoints"][h].items():
                near(scores[key],v)
        for t,s in enumerate(record["stages"]):
            assert len(s["checks"])==15 and s["heldout"]==ref["stages"][t]["heldout"]
            for row,original in zip(s["checks"],ref["stages"][t]["checks"]):
                assert {k:v for k,v in row.items() if k!="diagnostic"}==original
            if not t:
                continue
            last=s["checks"][-1]
            extra=last["diagnostic"]
            tested=extra["rows"]
            n=extra["count"]
            assert n==t*500 and set(tested)==set(names)
            real=tested["actual"]
            for r,key,loss in ((base,"initial","a_loss"),(ref,"terminal","b_loss")):
                near(real[key]*100/n,mean(x["seen"] for x in r["matrices"]["within"][t][:-1]))
                near(real[loss],r["stages"][t]["heldout"]["old"])
            for k in ("actual","shifted"):
                for j in ("a_loss","b_loss"):
                    near(tested[k][j],tested[k+"_reflection"][j])
            act=real["terminal"]-real["initial"]
            predicted=last["deploy"]["before"][0]-last["deploy"]["after"][0]
            for k,z in tested.items():
                assert all(math.isfinite(v) for v in z.values())
                assert 0<=z["won"]<=n-z["initial"] and 0<=z["lost"]<=z["initial"]<=n
                assert z["won"]-z["lost"]==z["terminal"]-z["initial"]
                assert 0<=z["common_loss"]<=min(z["lost"],real["lost"])
                assert 0<=z["common_win"]<=min(z["won"],real["won"])
                matched=z["common_win"]+z["common_loss"]
                assert 0<=z["reversed"]<=min(z["won"]+z["lost"],real["won"]+real["lost"])-matched
                rows.append(dict(order=order,seed=seed,task=t+1,n=n,method=k,**z,
                    true_difference=100*act/n,difference=100*(z["won"]-z["lost"])/n,
                    actual_changes=real["won"]+real["lost"],predicted_changes=z["won"]+z["lost"],
                    matched=matched,proxy_decrease=predicted,true_decrease=real["a_loss"]-real["b_loss"],
                    moment_error=max(extra["moments"].values())))
    assert len(rows)==cfg["transitions"]*len(names)
    return rows


def describe(items):
    nn=[z for z in items if z["true_difference"]!=0]
    num=sum(z["actual_changes"] for z in items)
    alt=sum(z["predicted_changes"] for z in items)
    hit=sum(z["matched"] for z in items)
    return dict(steps=len(items),nonzero=len(nn),
        correct=sum(z["difference"]*z["true_difference"]>0 for z in nn),
        proxy_correct=sum(z["proxy_decrease"]*z["true_difference"]>0 for z in nn),
        loss_correct=sum(z["true_decrease"]*z["true_difference"]>0 for z in nn),
        predicted_average=mean(z["difference"] for z in items),
        actual_average=mean(z["true_difference"] for z in items),
        mae=mean(abs(z["difference"]-z["true_difference"]) for z in items),
        zero_mae=mean(abs(z["true_difference"]) for z in items),
        samples=sum(z["n"] for z in items),real=num,predicted=alt,matched=hit,
        wrong_direction=sum(z["reversed"] for z in items),
        dice=2.*hit/max(num+alt,1),moment_error=max(z["moment_error"] for z in items))


def decide(cfg,rows):
    def group(batch):
        return {k:describe([z for z in batch if z["method"]==k]) for k in names}
    report=group(rows)
    groups={str(order):group([z for z in rows if z["order"]==order]) for order,_ in cfg["pairs"]}
    r=report["shifted"]
    mirror=report["shifted_reflection"]
    opts=cfg["thresholds"]
    lo,hi=opts["sign_fraction"]
    ok=bool(r["moment_error"]<=1.e-8 and report["actual"]["dice"]==1. and report["actual"]["mae"]==0)
    direction=(r["nonzero"]>=opts["min_nonzero"] and r["correct"]*hi>=lo*r["nonzero"] and
               r["correct"]>=max(r["proxy_correct"],r["loss_correct"])+opts["min_sign_gain"] and
               all(2*q["shifted"]["correct"]>=q["shifted"]["nonzero"]>0 for q in groups.values()))
    useful=r["mae"]<=opts["max_mae_fraction"]*r["zero_mae"] and r["dice"]>=opts["min_switch_dice"]
    extra=(r["correct"]>=mirror["correct"]+opts["min_sign_gain_over_reflection"] and
           r["mae"]<=opts["max_reflection_mae_ratio"]*mirror["mae"])
    return dict(verified=ok,direction=direction,useful=useful,extra=extra,
                qualifies=ok and direction and useful and extra,methods=report,by_order=groups)


def table(name,rows):
    with (out/name).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cfg=read(here/"lock.json")
    rows=audit(cfg)
    result=decide(cfg,rows)
    table("switches.csv",rows)
    collections=dict(all=result["methods"],**result["by_order"])
    table("summary.csv",[dict(order=o,method=k,**r) for o,g in collections.items() for k,r in g.items()])
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k not in ("methods","by_order")})
    for k,r in result["methods"].items():
        print(k,r["correct"],r["nonzero"],round(r["mae"],4),round(r["dice"],4))


if __name__=="__main__":
    main()
