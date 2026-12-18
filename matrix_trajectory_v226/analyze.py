"""Recompute every paired comparison from completed training-file holdout runs."""
from pathlib import Path
import json
import math
from statistics import mean,stdev
import sys

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0,str(root/"matrix_output_span_v222"))
from evaluation import load,rows,terminal,write


def verify_entry(entry,plan,rule,i,reference):
    assert entry["gpu"]==4 and entry["job"]==plan["jobs"][i] and entry["rule"]==rule
    assert entry["info"]==reference["info"] and entry["recipe"]==reference["recipe"]
    hundred = plan["reference"]==221
    n = 10 if hundred else 5
    assert len(entry["stages"])==n and entry["metrics"]["cl/n_tasks_done"]==n
    audits, details = [], []
    for j,(s,r) in enumerate(zip(entry["stages"],reference["stages"],strict=True)):
        assert s["lr"]==r["lr"] and s["stage"]==r["stage"]==j+1
        assert s["epochs"]==plan["epochs"]==(50 if hundred else 20)
        assert s["steps"]==r["steps"]==(1800 if hundred else 1420)
        if not hundred:
            assert s["draws"]==r["draws"]==j*1420 and s["stored_groups"]==r["stored_groups"]
        assert s["checks"]["blocks"]==len(s["checks"]["parts"])==22
        assert s["external_scalar_control"]==(rule=="matched" and j>0)
        assert s["checks"]["mean"]["uphill"]==0 and s["checks"]["mean"]["gradient_work"]>0
        for stat in s["grid"]:
            assert stat["n"]==(500 if hundred else 1000) and stat["hits"]+stat["cross"]==stat["within"]
            if hundred:
                assert sum(stat["predicted"])==stat["n"]
        parts = s["checks"]["parts"]
        key = dict(rule=rule,seed=entry["job"][3],task=j+1)
        audit = dict(**key,steps=s["steps"],history=s["optimizer_history"],
                     gram_cache=s["checks"]["cache_bytes"],seconds=s["secs"],peak_bytes=s["peak"])
        for field in ("rejected","zero_gradient","clipped_ray","null_ray","projected","extra_ray",
                      "at_face","adjusted","saturation","gain","length","effective_rank","turn","energy","leading"):
            audit[field] = mean(p.get(field,0.) for p in parts)
        for field in ("length_error","violated","negative","max_step"):
            audit[field] = max(p[field] for p in parts)
        assert audit["rejected"]<=plan["algorithm"]["reject_ceiling"]
        assert audit["length_error"]<=plan["algorithm"]["match_ceiling"]
        assert audit["negative"]==audit["violated"]==0 and audit["max_step"]<=1.000001
        if rule in ("path","absolute"):
            assert audit["history"]>0 and 0<=audit["leading"]<=audit["energy"]<=1.0001
            for k,p in enumerate(parts):
                assert len(p["kept"])<=plan["algorithm"]["capacity"] and all(0<=a<=j for a in p["kept"])
                details.append(dict(**key,block=k,energy=p["energy"],leading=p["leading"],
                                    radius=p["radius"],clipped=p["clipped_ray"],extra=p["extra_ray"],
                                    projected=p["projected"],adjusted=p["adjusted"],rejected=p["rejected"],
                                    born=" ".join(str(a+1) for a in p["kept"])))
        else:
            assert audit["history"]==0 and audit["clipped_ray"]==0
        audits.append(audit)
    return audits,details


def summary(sample,name):
    keys = list(sample[0])
    return dict(contrast=name,n=len(sample),**{k:mean(q[k] for q in sample) for k in keys},
                AP_sd=stdev(q["AP"] for q in sample))


def decide(plan,diffs):
    def preserves(sample,threshold):
        return all(mean(x[k] for x in sample)>=-threshold-1.e-8 for k in ("learn","last"))
    def improves(sample):
        return all(x["AP"]>0 and x["old"]>0 for x in sample)
    def mechanism(other):
        s = diffs[other]
        return improves(s) and mean(x["AP"] for x in s)>=plan["minimum_history_gain"]-1.e-8 and (
               preserves(s,plan["mechanism_tolerance"]))
    s = diffs["reference"]
    return dict(performance=improves(s) and mean(x["AP"] for x in s)>=plan["ap_gain"]-1.e-8 and
                mean(x["AF"] for x in s)<0 and preserves(s,plan["tolerance"]),
                above_double=all(x["AP"]>0 for x in diffs["double"]),
                above_free=mechanism("free"),above_matched=mechanism("matched"),
                history=mechanism("free") and mechanism("matched"),cross_term=mechanism("absolute"))


def analyze(folder=here):
    out = folder/"results"
    plan = load(folder/"plan.json")
    assert plan["reference"] in (220,221)
    hundred = plan["reference"]==221
    prev = root/("class_transfer_pair_v221" if hundred else "class_replay_pair_v220")
    double = root/("class_hundred_radius_v225" if hundred else "class_ten_radius_v224")
    controls = {"reference":prev,"rms":prev,"double":double}
    arms = ["path","absolute","free","matched"]
    assert plan["development_only"] and plan["frozen"] and plan["rules"]==arms*2
    assert all((out/f"run-{i}.json").is_file() for i in range(8)), "All eight runs must be complete."
    for name,source in controls.items():
        ref = load(source/"plan.json")
        assert all(plan[k]==ref[k] for k in ("source","train","heldout","partition","transfer","epochs",
                                             "offset","derpp","rate","clip","target","learning_rate") if k in ref)
    audit,detail,records,stages,cells,values,seeds,first = [],[],[],[],[],{},[],[]
    for k in range(2):
        block = {name:load(f/"results"/f"run-{idx}.json")
                 for (name,f),idx in zip(controls.items(),(plan["baseline"][k],plan["uniform"][k],
                                                            plan["scaled_reference"][k]),strict=True)}
        seed = block["rms"]["job"][3]
        seeds.append(seed)
        for j,name in enumerate(arms):
            i = 4*k+j
            row = load(out/f"run-{i}.json")
            a,d = verify_entry(row,plan,name,i,block["rms"])
            audit.extend(a)
            detail.extend(d)
            block[name] = row
        for name,entry in block.items():
            assert entry["job"][3]==seed and entry["info"]==block["rms"]["info"] and entry["rule"]==name
            measurements = terminal(entry)
            count = len(entry["stages"])
            weighted = ((count-1)*measurements["old"]+measurements["last"])/count
            assert math.isclose(measurements["AP"],weighted,abs_tol=1.e-8)
            values[name,seed] = measurements
            records.append(dict(rule=name,seed=seed,**measurements,seconds=entry["elapsed"],
                                peak=max(s["peak"] for s in entry["stages"])))
            _,grid,curve = rows(entry,"paired" if name in arms else "archived","")
            cells.extend(grid)
            stages.extend(curve)
            if name in arms:
                same = entry["stages"][0]["grid"]==block["path"]["stages"][0]["grid"]
                first.append(dict(rule=name,seed=seed,same_first_grid=same))
    assert len(set(seeds))==2 and all(q["same_first_grid"] for q in first), first
    names = list(controls)+arms
    means = [summary([values[n,s] for s in seeds],n) for n in names]
    pairs, diffs = [],{}
    for a,b in [("path",b) for b in names if b!="path"]+[("absolute","free"),("free","double"),("matched","free")]:
        key = a+"_minus_"+b
        sample = []
        for s in seeds:
            x,y = values[a,s], values[b,s]
            diff = {k:x[k]-y[k] for k in x}
            pairs.append(dict(contrast=key,seed=s,**diff))
            sample.append(diff)
        means.append(summary(sample,key))
        if a=="path":
            diffs[b] = sample
    decision = decide(plan,diffs)
    decision.update(steps=sum(x["steps"] for x in audit),trajectories=len(arms)*len(seeds),
                    first_equal=all(x["same_first_grid"] for x in first),
                    max_length_error=max(r["length_error"] for r in audit),
                    max_violation=max(r["violated"] for r in audit),
                    max_rejection=max(r["rejected"] for r in audit))
    for file,table in (("audit",audit),("directions",detail),("runs",records),("matrix",cells),
                       ("stages",stages),("pairs",pairs),("summary",means),("first",first)):
        write(out,file,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    for row in means:
        print(row["contrast"],*[round(row[k],3) for k in ("AP","AF","old","learn","last","cross")])
    print(decision)
    return decision


if __name__=="__main__":
    analyze()
