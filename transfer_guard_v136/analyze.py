"""Pure standard library. Run from the version directory."""
from pathlib import Path
from statistics import mean
from math import isfinite
import json, csv

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
ids=sorted(sum(cfg["lanes"],[]))
methods=cfg["signals"]+["safe_full","plain_full","reverse","plus","minus"]
keys=["old","new","within","new_within","nll","new_nll"]
eps=1e-8


def dump(file,rows):
    with (out/(file+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(values):
    x,y=values
    return [x["seen"],y["seen"],x["within"],y["within"],x["nll"],y["nll"]]


def verify():
    trials,attempts,checks=[],[],[]
    assert len(ids)==len(list(out.glob("pair-??.json")))==16
    for i in ids:
        file=f"pair-{i:02d}.json"
        result=json.loads((out/file).read_text())
        old=json.loads((Path("../transfer_rotation_v135/results")/file).read_text())
        meta=result["meta"]
        assert result["done"] and meta["i"]==i and meta["setting"]==old["kind"]
        assert all(meta[k]==old[k] for k in ("arm","order","seed"))
        assert result["initial"]==old["initial"] and result["original"]==old["original"]
        assert result["count"]==old["matrices"] and result["initial"]["seen"]>0
        orig=metrics(result["original"])
        guard=result["guard"]
        assert len(result["trials"])==2
        for rep,record in enumerate(result["trials"]):
            assert set(record)==set(methods)
            for name,t in record.items():
                info=dict(**meta,rep=rep,method=name)
                a=t["angle"]
                assert a in cfg["angles"]
                if name in cfg["signals"]:
                    dec=t["decision"]
                    assert a==dec["angle"]
                    hist=dec["attempts"]
                    assert [r["angle"] for r in hist]==cfg["angles"][:min(4,cfg["angles"].index(a)+1)]
                    assert name=="plain" or dec["new"]<=0
                    for j,r in enumerate(hist):
                        ok=r["correct"]>=guard["correct"] and r["ce"]<=guard["ce"]+cfg["ce_slack"]
                        assert r["ok"]==ok==(r["angle"]==a)
                        assert r["n"]==guard["n"] and max(r[k] for k in ("inverse","spectrum","fro"))<cfg["tolerance"]
                        attempts.append(dict(**info,**r,base_ce=guard["ce"],base_correct=guard["correct"],
                            dual=dec["dual"],new_slope=dec["new"],proxy_slope=dec["proxy"]))
                elif name.endswith("_full"):
                    assert a==10
                else:
                    assert a==record["safe"]["angle"]
                if a:
                    assert max(t[k] for k in ("inverse","spectrum","fro"))<cfg["tolerance"]
                    assert t["min_distance"]>0
                else:
                    assert t["scores"]==result["original"]
                vals=metrics(t["scores"])
                assert all(map(isfinite,vals))
                trials.append(dict(**info,angle=a,distance=t.get("distance",0),spectrum=t.get("spectrum",0),
                    **{k:x-y for k,x,y in zip(keys,vals,orig)}))
        checks.append(dict(**meta,base_old=orig[0],base_new=orig[1],initial=result["initial"]["seen"],
                           **{k:result[k] for k in ("count","selection_seconds","selection_mib","seconds","mib")}))
    return trials,attempts,checks


def analyze():
    trials,attempts,checks=verify()
    paired=[]
    for i in ids:
        batch=[x for x in trials if x["i"]==i]
        by={}
        for m in methods:
            group=[x for x in batch if x["method"]==m]
            assert len(group)==2
            by[m]={k:mean(x[k] for x in group) for k in keys+["angle","distance"]}
        by["matched"]={k:(by["plus"][k]+by["minus"][k])/2 for k in by["plus"]}
        for m,d in by.items():
            paired.append(dict(**{k:batch[0][k] for k in ("i","setting","arm","order","seed")},method=m,
                        **d,contrast=d["old"]-by["reverse"]["old"],vs_matched=d["old"]-by["matched"]["old"],
                        vs_random=d["old"]-by["random"]["old"]))
    summary=[]
    gate=cfg["gate"]
    for kind in cfg["settings"]+["all"]:
        for m in methods+["matched"]:
            rows=[r for r in paired if (kind=="all" or r["setting"]==kind) and r["method"]==m]
            n=len(rows)
            w=sum(r["old"]>eps for r in rows)
            drops=sum(r["new"] < -gate["cost"]-eps for r in rows)
            s={k:mean(r[k] for r in rows) for k in keys+["angle","contrast","vs_matched","vs_random"]}
            summary.append(dict(setting=kind,method=m,n=n,wins=w,drops=drops,worst=min(r["new"] for r in rows),
                                **s))
    gates={}
    for r in summary:
        if r["setting"]=="all" or r["method"]!="safe":
            continue
        gates[r["setting"]]=dict(gain=r["old"]>=gate["old"]-eps,new=r["new"]>=-gate["cost"]-eps,
              wins=r["wins"]/r["n"]>=gate["share"],contrast=r["contrast"]>=gate["contrast"]-eps,
              matched=r["vs_matched"]>=gate["contrast"]-eps,random=r["vs_random"]>eps)
    decision=dict(gates=gates,passed=all(all(row.values()) for row in gates.values()),
                  max_spectrum=max(x["spectrum"] for x in trials+attempts),attempts=len(attempts),
                  selected=sum(x["angle"]>0 for x in trials if x["method"]=="safe"),
                  drops=[r["i"] for r in paired if r["method"]=="safe" and r["new"]<-gate["cost"]-eps])
    for name,data in [("trials",trials),("guard",attempts),("checks",checks),("paired",paired),("summary",summary)]:
        dump(name,data)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    analyze()
