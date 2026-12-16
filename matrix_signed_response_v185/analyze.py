"""Check the actual selected paths, and report both baselines and the carry ablation."""
from pathlib import Path
from statistics import mean
import json
import importlib.util
import sys

here = Path(__file__).resolve().parent
out = here/"results"
ref = here.parent/"hundred_development_v181"
prev = here.parent/"matrix_total_response_v183"
spec = importlib.util.spec_from_file_location("pooled",prev/"analyze.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from metrics import read, save, score, compare

widths = (64,128,256,2048,2048)
elements = tuple(a*b for a,b in zip(widths,base.dims,strict=True))
size = dict(reset=base.size, signed=base.size+4*sum(elements))
rules = ("signed","reset")


def verify(s, method):
    assert s["optimizer_history"] == (0 if s["stage"]==10 else size[method])
    baseline = dict(s, optimizer_history=0 if s["stage"]==10 else base.size)
    if s["stage"]>1:
        c = s["checks"]
        assert 0 <= c["active"] <= 1. and c["violation"] >= -1.e-4
        assert 0. < c["retained"] <= 1.00001 and c["after"] >= -1e-5
        baseline["checks"] = dict(c, mean_work=c["mean"]["gradient_work"])
        steps = s["selected_step"]
        schedule = s["lr"]+[[steps,0.]]
        r2 = sum((min(k,steps)-j)*(r*.002)**2 for (j,r),(k,_) in
                 zip(schedule,schedule[1:]) if j < steps)
        for count,z in zip(elements,s["constraints"],strict=True):
            assert z["local"] >= -1.e-8 and z["risk_change"] <= z["bound"]*1.001+1.e-7
            assert abs(z["risk_change"]-z["local"]-z["mixed"]) < 1.e-7
            assert abs(z["bound"]-r2*count*z["energy"]/z["price"]) < 1e-5*z["bound"]+1e-10
            if method == "reset" or s["stage"]==2:
                assert z["mixed"] == 0
    base.validate(baseline,"pooled")


def check_history(raw, method, logs, stages):
    running = [0.]*5
    for s in raw["stages"]:
        verify(s,method)
        if s["stage"]==1:
            continue
        c = s["checks"]
        labels = dict(rule=method,seed=raw["job"][3],stage=s["stage"])
        stages.append(dict(**labels,steps=s["steps"],selected=s["selected_step"],
                      first=100*s["masked"][-1],cos=c["mean"]["gradient_cos"],
                      **{k:c[k] for k in ("weight_ratio","active","before","after","violation","retained")}))
        for i,z in enumerate(s["constraints"]):
            running[i] += z["risk_change"]
            if method=="signed":
                assert running[i]>=-1.e-6
            logs.append(dict(**labels,matrix=i, **z,
                             accumulated=running[i] if method=="signed" else "",
                             bound_fraction=z["risk_change"]/z["bound"]))


def analyze():
    plan, original, prior = [read(x/"plan.json") for x in (here,ref,prev)]
    assert all(plan[k] == original[k] == prior[k] for k in
               ("partition","source","heldout","rate","target","tolerance","ap_gain"))
    assert all(plan[k] == prior[k] for k in ("examples","patches","radius"))
    assert plan["rules"] == list(rules)*2
    assert plan["jobs"] == [[2,0,0,s,1] for s in (83101,83102) for _ in rules]
    paths = [out/f"run-{i}.json" for i in range(4)]
    assert all(p.is_file() for p in paths)
    rows = [read(p) for p in paths]
    logs, stages, pairs, scores = [], [], {m:[] for m in rules}, {}
    for a in (0,1):
        i,j,k = 2*a,2*a,3*a
        before = read(ref/"results"/f"run-{i}.json")
        old = read(prev/"results"/f"run-{k}.json")
        assert before["job"] == original["jobs"][i] and old["job"] == prior["jobs"][k]
        assert old["rule"] == "pooled" and before["rule"] == "reference"
        scores[a,"pooled"] = score(old, prior, k, [], 2, "pooled", 4, "development",
                                   lambda s:base.validate(s,"pooled"))
        for t in (0,1):
            x,y = [z["stages"][t] for z in rows[j:j+2]]
            assert all(x[key]==y[key] for key in ("epochs","steps","selected_epoch","lr","masked","all"))
            if t==0:
                assert x["masked"] == old["stages"][t]["masked"]
        for q,method in enumerate(rules,j):
            raw = rows[q]
            assert raw["job"] == old["job"] and raw["info"] == old["info"] and raw["rule"] == method
            check_history(raw,method,logs,stages)
            scores[a,method] = score(raw, plan, q, [], 2, method, 4, "development",
                                     lambda s:verify(s,method))
            pairs[method].append(((i,before,4),(q,raw,4)))
    assert len(logs)==180 and len(stages)==36
    results, eligible, contrasts = {}, [], []
    for method in rules:
        dec = compare(here,2,pairs[method],"development",method+"-",method,lambda s:verify(s,method))
        results[method] = dec
        vals = [scores[i,method]["ap"]-scores[i,"pooled"]["ap"] for i in (0,1)]
        if dec["passed"] and mean(vals)>1e-8:
            eligible.append((method,mean(vals)))
    checks = {}
    for a,b in (("signed","pooled"),("reset","pooled"),("signed","reset")):
        diff = []
        for i in (0,1):
            x,y = scores[i,a], scores[i,b]
            diff.append(dict(candidate=a, control=b, seed=x["seed"],
                        **{k:x[k]-y[k] for k in ("ap","old","af","learn","last","first","steps","elapsed_min")}))
        contrasts.extend(diff)
        checks[a+"_"+b] = dict(both=all(z["ap"]>1e-8 for z in diff), old=mean(z["old"] for z in diff)>1e-8,
                                learn=mean(z["learn"] for z in diff)>=-2.5-1.e-8,
                                last=mean(z["last"] for z in diff)>=-2.5-1.e-8)
    chosen = eligible[0][0] if eligible else None
    if len(eligible)==2 and eligible[0][1]-eligible[1][1] <= .5+1.e-8:
        chosen = "reset"
    results.update(selection=chosen, checks=checks, transfer_bytes=size)
    for name,data in (("constraints",logs),("stages",stages),("contrasts",contrasts)):
        save(out,name,data)
    (out/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print("selection",chosen,"checks",checks)


if __name__ == "__main__":
    analyze()
