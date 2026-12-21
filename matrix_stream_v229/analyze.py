"""Offline validation and paired CIFAR-10 development readout."""
import csv
import json
import math
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.study import validate
from matrix_trajectory_v228.plans import prior, load, case
from matrix_trajectory_v228.fixed_groups import summary, transitions


def write(folder, name, values):
    with (folder/(name+".csv")).open("w",newline="") as f:
        fields = list(dict.fromkeys(k for row in values for k in row))
        stream = csv.DictWriter(f,fields,lineterminator="\n")
        stream.writeheader()
        for row in values:
            stream.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def audit(p,r,i,*,separate_counts=None):
    assert r["job"] == p["jobs"][i] and r["gpu"] == p["devices"][i] == 7
    assert r["version"] == p["version"] and r["parameters"] == p["parameters"][i]
    assert r["rule"] == p["rules"][i] and r["recipe"] == p["derpp"]
    assert r["metrics"]["cl/n_tasks_done"] == len(r["stages"]) == 5
    seed = r["job"][3]
    refs = {}
    if seed in (73621,73622):
        index = seed-73621
        refs = {k:prior("ten",index,k) for k in ("reference","free","path","absolute","double")}
        if index==0:
            refs["v228"] = load(case("pilot")/"results"/"run-0.json")
    base = prior("ten",int(seed==73622),"rms")
    assert r["info"] == base["info"]
    assert abs(r["stages"][-1]["af"]-r["metrics"]["cl/forgetting"])<1e-7
    final = r["stages"][-1]
    n = sum(g["n"] for g in final["grid"])
    grouped = sum(g["hits"] for g in final["grid"])
    assert n==5000 and [g["n"] for g in final["grid"]]==[1000]*5
    assert all(abs(z-grouped/n)<1.e-7 for z in (final["ap"],r["metrics"]["cl/avg_acc"]))
    # The upstream full-data loader re-batches the same examples in file
    # order. Keep discrepancies explicit and stop on any unreviewed mismatch.
    full = r["metrics"]["final/acc_full"]
    assert 0.<=full<=1. and abs(n*full-round(n*full))<1.e-6
    if separate_counts is None:
        assert grouped==round(n*full)
    else:
        assert (grouped,round(n*full))==separate_counts
    for j,(s,t) in enumerate(zip(r["stages"],base["stages"],strict=True)):
        assert s["steps"] == 1420 and s["epochs"] == 20 and s["draws"] == 1420*j
        assert all(s[k] == t[k] for k in ("stage","steps","epochs","lr","rates"))
        assert sum(s["stored_groups"])==200 and not sum(s["stored_groups"][j+1:])
        if refs:
            assert s["stored_groups"] == t["stored_groups"]
        a = s["checks"]
        assert a["blocks"] == 22 and a["steps"] == a["min_steps"] == 1420
        assert s["optimizer_history"] == a["history_bytes"]
        assert all(math.isfinite(v) for v in a["totals"].values())
        assert a["totals"]["count"] == 1420*22
    return refs


def prespecified(scores,contrasts):
    """Apply only the single-seed screens defined before the paired launches."""
    def select(rule):
        r, = (v for v in contrasts if v["row"]==0 and v["against"]==rule)
        return r
    def gate(flags):
        return dict(flags=flags,passed=all(flags.values()))
    ref = select("reference")
    main = dict(ap=scores[0]["AP"]>41.+1.e-8,old=ref["old"]>1.e-8,af=ref["AF"]< -1.e-8,
                learn=ref["learn"]>=-2.5-1.e-8,last=ref["last"]>=-2.5-1.e-8)
    value = dict(candidate=scores[0]["rule"],performance=gate(main))
    if len(scores)==2:
        candidate,base = scores
        assert candidate["seed"]==base["seed"]==73621
        delta = {k:candidate[k]-base[k] for k in ("AP","old","AF","learn","last","end_loss","cross","within")}
        value["candidate_minus_control"] = delta
        value["history"] = gate(dict(ap=delta["AP"]>=.5-1.e-8,old=delta["old"]>1.e-8,
                                     learn=delta["learn"]>=-1.-1.e-8,last=delta["last"]>=-1.-1.e-8))
        value["net_drop_reduced"] = delta["end_loss"]< -1.e-8
    return value


def report(directory,*,separate_counts=None):
    if not __debug__:
        raise ValueError("enable assertions")
    p = validate(directory)
    out = directory/"results"
    scores, checks, curve, contrasts, cells, loaded = [],[],[],[],[],[]
    for i, job in enumerate(p["jobs"]):
        r = load(out/f"run-{i}.json")
        refs = audit(p,r,i,separate_counts=(separate_counts or {}).get(i))
        k = p.get("first_task_pair",{}).get(str(i))
        if k is not None:
            assert r["job"] == loaded[k]["job"] and r["stages"][0]["grid"] == loaded[k]["stages"][0]["grid"]
        tag = dict(row=i,rule=r["rule"],seed=job[3])
        stages = transitions(r)
        m = summary(r, stages)
        scores.append(dict(**tag,**m,seconds=r["elapsed"],peak=max(s["peak"] for s in r["stages"]),
                           history_bytes=max(s["optimizer_history"] for s in r["stages"])))
        curve.extend(dict(**tag,**s) for s in stages)
        for t,s in enumerate(r["stages"],1):
            checks.append(dict(**tag,task=t,**s["checks"]["totals"]))
            for g in s["grid"]:
                cells.append(dict(**tag,task=t,group=g["task"],hits=g["hits"],within=g["within"],
                                  cross=g["cross"],current=g["current"],n=g["n"]))
        for other in loaded:
            if other["job"] == r["job"]:
                refs[other["rule"]] = other
        for key, ref in refs.items():
            base = summary(ref, transitions(ref))
            contrasts.append(dict(**tag,against=key,**{k:m[k]-base[k] for k in m}))
        print(i,r["rule"],job[3],{k:round(m[k],3) for k in
              ("AP","old","AF","learn","last","second","within","to_last")})
        loaded.append(r)
    for key,table in (("scores",scores),("switches",curve),("checks",checks),("contrasts",contrasts),("cells",cells)):
        if table:
            write(out,key,table)
    if p["version"] in (229,230,232):
        decision = prespecified(scores,contrasts)
        (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    return scores


if __name__ == "__main__":
    report(here)
