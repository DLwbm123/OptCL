"""Decompose in-stream conflict and final accuracy without using test images."""
from pathlib import Path
from statistics import mean
import json
import sys

here = Path(__file__).resolve().parent
out = here/"results"
prev = here.parent/"hundred_development_v181"
original = here.parent/"matrix_channel_response_v184"
sys.path.insert(0,str(original))
from switch import phases
from metrics import read, save, compare, score
methods = ("guard","balance")


def diagnostic(raw, phases_table, progress, cells):
    role = raw["rule"]
    seed = raw["job"][3]
    inside, whole = {}, {}
    for s in raw["stages"]:
        t = s["stage"]
        assert s["optimizer_history"] == 0
        if t == 1:
            assert s["separated"] == 0 and not s["split"]
        else:
            assert s["separated"] == s["steps"]
            x = s["split"]
            assert all(0 <= x[k] <= 1 for k in ("negative_current","negative_replay","conflict",
                                              "after_current","after_replay","relative_replay","zero"))
            progress.append(dict(method=role,seed=seed,stage=t,steps=s["steps"],**x))
        assert len(s["all"]) == len(s["within"]) == t
        for j,(a,b) in enumerate(zip(s["all"],s["within"],strict=True),1):
            count = raw["info"]["tests"][j-1]
            assert 0<=a<=b<=1 and abs(count*b-round(count*b))<1.e-5
            whole[t,j],inside[t,j] = 100*a,100*b
            cells.append(dict(method=role,seed=seed,stage=t,task=j,all=100*a,
                              within=100*b,cross=100*(b-a),n=count))
    n = len(raw["stages"])
    for kind,z in [("all",whole),("within",inside),("cross",{k:inside[k]-whole[k] for k in whole})]:
        phases_table.append(dict(method=role,seed=seed,metric=kind,**phases(z),
                            old=mean(z[n,k] for k in range(1,n)),last=z[n,n]))


def analyze():
    plan = read(here/"plan.json")
    prior = read(prev/"plan.json")
    channel = read(original/"plan.json")
    assert plan["rules"] == list(methods)*2
    assert plan["jobs"] == channel["jobs"] and plan["devices"]==[4]*4
    assert all(plan[k]==prior[k]==channel[k] for k in
               ("source","partition","heldout","target","rate","tolerance","ap_gain"))
    files = [out/f"run-{j}.json" for j in range(4)]
    assert all(p.is_file() for p in files)
    rows = [read(p) for p in files]
    table, cells, views, progress, eligible, results = [], [], [], [], [], {}
    for idx,method in enumerate(methods):
        pairs = []
        scores = []
        for j in [idx,idx+2]:
            i = j-idx+4
            ref = read(prev/"results"/f"run-{i}.json")
            uniform = read(prev/"results"/f"run-{i+1}.json")
            raw = rows[j]
            assert raw["job"] == uniform["job"] and raw["info"]==uniform["info"]
            assert raw["stages"][0]["all"] == uniform["stages"][0]["all"]
            assert ref["job"] == prior["jobs"][i] and uniform["job"]==prior["jobs"][i+1]
            assert raw["rule"] == method and uniform["rule"]=="rms"
            x = score(raw,plan,j,[],3,method,4,"development")
            y = score(uniform,prior,i+1,[],3,"rms",4,"development")
            table.append(dict(method=method,seed=x["seed"],
                              **{k:x[k]-y[k] for k in ("ap","old","af","learn","last","first")}))
            diagnostic(raw,views,progress,cells)
            scores.append(x["ap"])
            pairs.append(((i,ref,4),(j,raw,4)))
        condition = compare(here,3,pairs,"development",method+"-",method)
        a = [t for t in table if t["method"]==method]
        check = all(t["ap"]>1.e-8 for t in a) and mean(t["old"] for t in a)>1.e-8
        results[method]=dict(versus_fogo=condition,beats_uniform=check)
        if condition["passed"] and mean(scores)>10.38+1.e-8:
            eligible.append((method,mean(scores)))
    choice = eligible[0][0] if eligible else None
    if len(eligible)==2 and eligible[1][1]>eligible[0][1]+.5+1.e-8:
        choice = eligible[1][0]
    assert len(views)==12 and len(cells)==220 and len(progress)==36
    for method in methods:
        for kind in ("all","within","cross"):
            a = [x for x in views if x["method"]==method and x["metric"]==kind]
            views.append(dict(method=method,seed="mean",metric=kind,
                              **{k:mean(z[k] for z in a) for k in list(a[0])[3:]}))
    for key,z in (("vs-uniform",table),("split",progress),("boundary",cells),("switch",views)):
        save(out,key,z)
    results.update(selection=choice)
    (out/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print("selection",choice)
    print((out/"vs-uniform.csv").read_text())


if __name__=="__main__":
    analyze()
