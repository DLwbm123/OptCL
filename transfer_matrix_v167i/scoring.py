"""Integer endpoint checks and exact descriptive paired differences. Standard library."""
from fractions import Fraction as F
from statistics import mean
import json
from pathlib import Path

cfg = json.loads(Path("lock.json").read_text())
root = Path("results")
names = (cfg["primary"],cfg["reference"])


def get(name):
    return json.loads((root/name).read_text())


def result_name(model,pos,arm):
    return f"record-{4*cfg['models'].index(model)+pos}-{names.index(arm)}.json"


def metrics(data):
    split = data["split"]
    assert split=="official" and data["model"] in cfg["models"]
    settings = cfg[split]
    assert [data["order"],data["seed"]] in settings["pairs"]
    assert sorted(sum(data["classes"],[]))==list(range(100))
    assert all(len(c)==10 for c in data["classes"]) and len(data["stages"])==10
    n = settings["size_eval"]
    scale = F(100,n)
    scores = []
    for i,stage in enumerate(data["stages"]):
        assert stage["stage"]==i and stage["steps"]==settings["updates"]
        assert stage["frozen_rows"]==10*i and stage["n_train"]==settings["size_train"]
        assert len(stage["counts"])==i+1 and stage["seconds"]>0
        for row in stage["counts"]:
            a,b,c = (row[k] for k in ("seen","within","cross"))
            assert all(isinstance(j,int) for j in (a,b,c))
            assert 0<=a<=b<=n and b-a<=c<=n-a
        scores.append([s["seen"]*scale for s in stage["counts"]])
        if data["arm"]==cfg["primary"]:
            assert stage["state_count"]==min(i+1,9)
            assert stage["probes"]==(96 if i<9 else 0)
            if i:
                r = stage["checks"]
                assert r["prior_rank"]==8*i and r["active_rank"]==8 and r["history_count"]==i
                assert max(r[k] for k in ("slope_error","current_error","signature_error","previous_turn_error"))<1e-4
            if 0<i<9:
                assert stage["bytes"]>data["stages"][i-1]["bytes"]
        else:
            assert data["arm"]==cfg["reference"]
            assert stage["rates"]==cfg["rates"]
            prior = None if i==0 else data["stages"][i-1]["frozen"]
            assert stage["loaded"]==prior and stage["probes"]==0
            for key in ("backbone","head"):
                states = stage["frozen"][key]
                assert states["tasks"]==list(range(i+1))
                assert states["centers"]>(prior[key]["centers"] if prior else 0)
    c = data["confusion"]
    hits = data["class_hits"]
    assert len(hits)==100 and all(0<=p<=n//10 for p in hits)
    assert len(c)==10 and all(len(r)==10 and sum(r)==n and min(r)>=0 for r in c)
    final = data["stages"][-1]["counts"]
    for j,r in enumerate(final):
        assert sum(hits[10*j:10*(j+1)])==r["seen"] and n-c[j][j]==r["cross"]
    diag = [r[-1] for r in scores]
    old = mean(scores[-1][:-1])
    within = mean(r["within"]*scale for r in final[:-1])
    result = dict(acc=mean(scores[-1]),af=mean(max(r[i] for r in scores[i:])-a
                   for i,a in enumerate(scores[-1][:-1])),plasticity=mean(diag),
                last=diag[-1],old=old,aaa=mean(map(mean,scores)),
                bwt=mean(a-b for a,b in zip(scores[-1][:-1],diag[:-1])),
                first=scores[-1][0],old_within=within,old_lost=within-old,
                new_lost=final[-1]["within"]*scale-diag[-1])


    assert result["acc"]==result["plasticity"]+F(9,10)*result["bwt"]
    result["retention_component"] = F(9,10)*result["bwt"]
    result["peak_minus_first"] = result["af"]+result["bwt"]
    result["first_nine_at_entry"] = mean(diag[:-1])
    return result


def pair(model,pos):
    order,seed = cfg["official"]["pairs"][pos]
    x,y = (get(result_name(model,pos,a)) for a in names)
    assert all(x[k]==y[k] for k in ("order","seed","classes","split","model","device"))
    assert x["device"] in (5,6)
    assert (x["order"],x["seed"],x["split"],x["model"])==(order,seed,"official",model)
    assert (x["arm"],y["arm"])==names
    a,b = metrics(x),metrics(y)
    return x,y,a,b,{k:v-b[k] for k,v in a.items()}


def assess(rows):
    opts = cfg["gate"]
    assert len(rows)==4
    d = {k:mean(r[k] for r in rows) for k in rows[0]}
    checks = dict(old_gain=d["old"]>=opts["old"],
                  old_majority=sum(r["old"]>0 for r in rows)>=opts["official_old_wins"],
                  higher_acc=d["acc"]>opts["acc"],less_forgetting=d["af"]<opts["af"],
                  plasticity=d["plasticity"]>=opts["plasticity"],last=d["last"]>=opts["official_last"])
    return dict(passed=all(checks.values()),checks=checks,mean_diff={k:float(v) for k,v in d.items()},
                positive_plasticity=d["plasticity"]>0,positive_last=d["last"]>0)
