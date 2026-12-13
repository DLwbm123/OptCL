"""Standard-library paired analysis. Statistical unit = one training stream."""
from itertools import product
from pathlib import Path
from statistics import mean
from math import isfinite
import csv
import json

out=Path("results")
prev=Path("../transfer_spectrum_v134/results")
cfg=json.loads(Path("lock.json").read_text())
signals=cfg["signals"]
sides=cfg["sides"]
kinds=cfg["settings"]
metrics=("old","new","within","new_within","nll","new_nll")


def scores(z):
    o,n=z
    return dict(old=o["seen"],new=n["seen"],within=o["within"],new_within=n["within"],
                nll=o["nll"],new_nll=n["nll"])


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load():
    expected=set(product(range(cfg["repeats"]),signals,sides,(1,-1)))
    assert sorted(cfg["eligible"])==[i for i in range(1,19) if i not in (9,18)]
    assert len(list(out.glob("pair-??.json")))==18
    rows,checks=[],[]
    for i in range(1,19):
        file=f"pair-{i:02d}.json"
        p=json.loads((prev/file).read_text())
        r=json.loads((out/file).read_text())
        train=json.loads((out/f"train-{i:02d}.json").read_text())
        assert r["i"]==train["i"]==i and train["checks"] and r["zero_verified"]
        assert r["kind"]==p["setting"] and r["split"]=="development"
        assert all(p[k]==r[k] for k in ("arm","seed","order","initial"))
        assert r["original"]==p["frames"][-1]["scores"]
        assert (i in cfg["eligible"]) == (r["initial"]["seen"]>0)
        trials=r["trials"]
        assert len(trials)==len(expected) and expected=={
            (t["rep"],t["signal"],t["side"],t["sign"]) for t in trials}
        meta=dict(i=i,kind=r["kind"],arm=r["arm"],seed=r["seed"],order=r["order"],
                  eligible=i in cfg["eligible"],initial=r["initial"]["seen"])
        base=scores(r["original"])
        for t in trials:
            obs=scores(t["scores"])
            diag={k:v for k,v in t.items() if k!="scores"}
            assert max(t[k] for k in ("spectrum","inverse","fro"))<cfg["spectrum_tolerance"]
            assert t["min_distance"]>0
            assert all(isfinite(v) for v in list(obs.values())+[t[k] for k in
                       ("spectrum","inverse","fro","distance","min_distance","max_distance")])
            rows.append(dict(**meta,**diag,**obs,forget=meta["initial"]-obs["old"],
                             **{"base_"+k:v for k,v in base.items()}))
        checks.append(dict(**meta,matrices=r["matrices"],trials=len(trials),
                      **{k:max(t[k] for t in trials) for k in ("spectrum","inverse","fro")},
                      train_seconds=train["seconds"],audit_seconds=r["seconds"],
                      peak_mib=r["peak_mib"]))
    return rows,checks


def avg(rows,k):
    return mean(x[k] for x in rows)


def paired(rows):
    data=[]
    for i,side in product(range(1,19),sides):
        group=[r for r in rows if r["i"]==i and r["side"]==side]
        for signal in signals:
            pos=[r for r in group if r["signal"]==signal and r["sign"]==1]
            neg=[r for r in group if r["signal"]==signal and r["sign"]==-1]
            rand=[r for r in group if r["signal"]=="random"]
            assert len(pos)==len(neg)==len(rand)//2==cfg["repeats"]
            m=pos[0]
            t={k:m[k] for k in ("i","kind","arm","seed","eligible","side","signal")}
            for k in metrics:
                a,b=avg(pos,k),avg(neg,k)
                t["positive_"+k]=a
                t["negative_"+k]=b
                t["contrast_"+k]=a-b
                t["base_delta_"+k]=a-m["base_"+k]
                t["random_delta_"+k]=a-avg(rand,k)
            t["abs_gap"]=mean(abs(x["old"]-y["old"]) for x,y in zip(
                sorted(pos,key=lambda r:r["rep"]),sorted(neg,key=lambda r:r["rep"])))
            t["distance"]=avg(pos+neg,"distance")
            t["positive_forget"]=avg(pos,"forget")
            data.append(t)
    return data


def analyze():
    rows,checks=load()
    data=paired(rows)
    save("trials",rows)
    save("checks",checks)
    save("paired",data)
    groups=[]
    gate=cfg["gate"]
    for kind,signal,side in product(kinds+["excluded","eligible"],signals,sides):
        xs=[r for r in data if r["side"]==side and r["signal"]==signal and
            ((not r["eligible"]) if kind=="excluded" else
             (r["eligible"] and (kind=="eligible" or r["kind"]==kind)))]
        expected=dict(cnn=6,transformer=6,language=4,excluded=2,eligible=16)
        assert len(xs)==expected[kind]
        s=dict(kind=kind,signal=signal,side=side,n=len(xs),
               wins=sum(r["contrast_old"]>1e-7 for r in xs),
               losses=sum(r["contrast_old"]< -1e-7 for r in xs),
               base_wins=sum(r["base_delta_old"]>1e-7 for r in xs))
        s.update({k:avg(xs,k) for k in list(xs[0])[7:]})
        s["direction"]=(s["contrast_old"]>=gate["contrast"]-1e-8 and
                        s["wins"]/s["n"]>=gate["share"]-1e-8)
        s["joint"]=s["direction"] and all(
            s[prefix+"_old"]>=gate["old_gain"]-1e-8 and
            s[prefix+"_new"]>=-gate["new_cost"]-1e-8
            for prefix in ("base_delta","random_delta"))
        groups.append(s)
    save("summary",groups)
    def all_three(signal,side,k):
        return all(r[k] for r in groups if r["kind"] in kinds and r["signal"]==signal and r["side"]==side)
    decision={signal:{side:{k:all_three(signal,side,k) for k in ("direction","joint")}
              for side in sides} for signal in ["boundary","current"]}
    decision["advance"]=any(r["joint"] for r in decision["boundary"].values())
    decision["trials"]=len(rows)
    decision["matrix_checks"]=sum(r["matrices"]*r["trials"] for r in checks)
    decision["max_errors"]={k:max(r[k] for r in checks) for k in ("spectrum","inverse","fro")}
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    analyze()
