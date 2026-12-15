"""Prospective four-cell paired evaluation. Compute only after the locked phase completes."""
from itertools import product
from pathlib import Path
from statistics import mean
import json
from analyze import load,out,table
from contrast import paired,summary


def judge(group):
    assert len(group)==4
    x=summary(group)
    progress=x["plastic"]>=-1-1e-8 and x["last"]>=-1-1e-8
    keep=x["old"]>=.5-1e-8 and x["old_wins"]>=3
    overall=x["acc"]>1e-8 and x["af"]<-1e-8
    long=x["early"]>1e-8 and x["early_wins"]>=3
    local=x["old_early_local"]>1e-8 and sum(y["old_early_local"]>1e-8 for y in group)>=3
    return dict(progress=progress,old=keep,aggregate=overall,relaxed=progress and keep and overall,
                early=long,early_local=local,retention=progress and keep and overall and long and local)


def decide(n):
    cfg=json.loads(Path(f"phase{n}.json").read_text())
    assert cfg["confirmation"]
    records=load(n)
    pairs=cfg["pairs"]
    orders,seeds=map(set,zip(*pairs))
    assert len(orders)==len(seeds)==2 and sorted(map(tuple,pairs))==sorted(product(orders,seeds))
    a=cfg["primary"]
    arms=set(map(int,cfg["arms"]))
    assert {a,0,99}<=arms and a not in (0,99)
    assert set(records)==set(product(range(2),range(4),arms))
    rows=[]
    marginal=[]
    decisions={}
    for m in sorted({r["model"] for r in records.values()}):
        decisions[m]={}
        for b in sorted(arms-{a}):
            data=paired(n,a,n,b,m)
            result=summary(data)
            assert len({(v["order"],v["seed"]) for v in data})==4
            crit=judge(data)
            rows.append(dict(**result,**{"gate_"+k:int(v) for k,v in crit.items()}))
            decisions[m][b]=crit
            for col in ("order","seed"):
                for key in sorted(set(x[col] for x in data)):
                    part=[x for x in data if x[col]==key]
                    assert len(part)==2
                    marginal.append(dict(factor=col,level=key,**summary(part)))
    table(out/f"gates-{n}.csv",rows)
    table(out/f"margins-{n}.csv",marginal)
    report=dict(phase=n,primary=a,per_reference=decisions,
                both_vs_external=all(d[99]["relaxed"] for d in decisions.values()),
                both_long_vs_parent=all(d[0]["retention"] for d in decisions.values()))
    (out/f"decision-{n}.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    for p in sorted(Path(".").glob("phase[0-9]*.json")):
        cfg=json.loads(p.read_text())
        if cfg.get("confirmation"):
            print(decide(cfg["id"]))
