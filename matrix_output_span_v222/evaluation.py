"""Matched development readout for the two image streams. No test or replay inputs."""
from pathlib import Path
from statistics import mean,stdev
import json
import sys
root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"class_replay_pair_v220"))
from paired import accuracy, load, rows, write


def terminal(row):
    x = accuracy(row)
    stages = row["stages"]
    n = len(stages)
    old = stages[-1]["grid"][:-1]
    x["within"] = 100*mean(r["within"]/r["n"] for r in old)
    x["cross"] = x["within"]-x["old"]
    x["to_last"] = 100*mean(r["current"]/r["n"] for r in old)
    x["early"] = 100*mean(stages[-1]["all"][:n//2])
    x["next"] = 100*mean(stages[k+1]["all"][k] for k in range(n-1))
    if all("predicted" in r for r in old):
        x["pred_last"] = 100*mean(r["predicted"][-1]/r["n"] for r in old)
    return x


def study(folder,baseline,arms,verify,decide,expect_match=True):
    p = load(folder/"plan.json")
    out = folder/"results"
    prior = load(baseline/"plan.json")
    assert p["frozen"] and p["development_only"] and prior["frozen"]
    assert all(p[k]==prior[k] for k in ("source","partition","offset","heldout","epochs","train","derpp","rate","clip")
               if k in prior)
    assert len(p["jobs"])==2*len(arms) and p["rules"]==arms*2
    assert (baseline/"results"/"decision.json").exists()
    data,records,matrix,series,audit,matching = {},[],[],[],[],[]
    seeds = []
    for j in (0,1):
        before = [load(baseline/"results"/f"run-{idx}.json") for idx in [p["baseline"][j],p["uniform"][j]]]
        seed = before[0]["job"][3]
        seeds.append(seed)
        assert before[0]["rule"]=="reference" and before[1]["rule"]=="rms"
        current = []
        for k,rule in enumerate(arms):
            i = len(arms)*j+k
            row = load(out/f"run-{i}.json")
            assert row["rule"]==rule and p["jobs"][i]==row["job"]==before[1]["job"] and row["gpu"]==4
            assert row["recipe"]==before[1]["recipe"]
            for step,old in zip(row["stages"],before[1]["stages"],strict=True):
                assert step["steps"]==old["steps"] and step["epochs"]==p["epochs"]
                assert step["lr"]==old["lr"] and step["stage"]==old["stage"]
                verify(step,rule,seed,audit)
            match = row["stages"][0]["all"]==before[1]["stages"][0]["all"]
            matching.append(dict(rule=rule,seed=seed,first_equal=match))
            if expect_match:
                assert match
            current.append(row)
        for a in before+current:
            name = a["rule"]
            assert a["job"][3]==seed and a["info"]==before[1]["info"] and (seed,name) not in data
            item = data[seed,name] = terminal(a)
            records.append(dict(rule=name,seed=seed,**item,seconds=a["elapsed"]))
            _,cells,curve = rows(a,"reference" if a in before else "development","")
            series.extend(curve)
            matrix.extend(cells)
    assert len(set(seeds))==2
    summary,pairs=[],[]
    metrics = list(data[seeds[0],"reference"])
    def reduce(key,sample):
        summary.append(dict(contrast=key,n=len(sample),**{k:mean(r[k] for r in sample) for k in metrics},
                            AP_sd=stdev(r["AP"] for r in sample)))
    for name in ["reference","rms"]+arms:
        reduce(name,[data[s,name] for s in seeds])
    for i,name in enumerate(arms):
        for other in ["reference","rms"]+arms[i+1:]:
            key = f"{name}_minus_{other}"
            sample = []
            for seed in seeds:
                a,b = data[seed,name],data[seed,other]
                item = {k:a[k]-b[k] for k in metrics}
                pairs.append(dict(contrast=key,seed=seed,**item))
                sample.append(item)
            reduce(key,sample)
    stats = {r["contrast"]:r for r in summary}
    results = decide(stats,pairs,p)
    results.update(first=matching,development_only=True,paired_seeds=seeds)
    for name,values in (("summary",summary),("pairs",pairs),("runs",records),("matrix",matrix),
                        ("stages",series),("audit",audit)):
        if values:
            write(out,name,values)
    (out/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for r in summary:
        print(r["contrast"],*[round(r[k],3) for k in ("AP","AF","old","last","learn","within","to_last")])
    print(results)
    return results


def screen(summary,pairs,p,name):
    tag = name+"_minus_reference"
    dif = summary[tag]
    mask = [x for x in pairs if x["contrast"]==tag]
    assert len(mask)==2
    checks=dict(ap=dif["AP"]>=p["ap_gain"],wins=all(x["AP"]>0 for x in mask),
                old=all(x["old"]>0 for x in mask),af=dif["AF"]<0,
                learn=dif["learn"]>=-p["tolerance"],last=dif["last"]>=-p["tolerance"],
                native=all(x["AP"]>0 for x in pairs if x["contrast"]==name+"_minus_rms"))
    return dict(checks=checks,passed=all(checks.values()))
