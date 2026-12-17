"""Endpoint AP, within-group diagnostic, and signed effects. No selection on official tests."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def load(p):
    return json.loads(Path(p).read_text())


def write(folder, name, rows):
    with (folder/(name+".csv")).open("w", newline="") as f:
        d = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        d.writeheader()
        d.writerows(rows)


def accuracy(run):
    s, m = run["stages"], run["metrics"]
    n = len(s)
    last = s[-1]["all"]
    ap = mean(last)
    assert n in (5,10) and len(last)==n and abs(m["cl/avg_acc"]-ap)<1e-7
    assert all(len(stage["all"]) == k+1 for k,stage in enumerate(s))
    first = [r["all"][-1] for r in s]
    old = mean(last[:-1])
    core = dict(AP=ap, AF=m["cl/forgetting"], old=old, last=last[-1], learn=mean(first),
                first=first[0], end_loss=mean(first[:-1])-old, full=m["final/acc_full"],
                avg_peak=ap+m["cl/forgetting"])
    return {k:100*v for k,v in core.items()}


def rows(run, name, tag):
    stages = run["stages"]
    key = dict(setting=name, rule=run["rule"], seed=run["job"][3])
    r = dict(**key, **accuracy(run), seconds=run["elapsed"], source=tag)
    matrix, by_stage = [], []
    for k,s in enumerate(stages):
        scores = s["all"]
        by_stage.append(dict(**key, task=k+1, AP=100*mean(scores), learn=100*scores[-1],
                             old=100*mean(scores[:-1]) if k else ""))
        for j,score in enumerate(scores):
            cell = dict(**key, step=k+1, group=j+1, joint=100*score)
            diag = dict(within="", gap="", to_current="", to_past="", to_future="")
            if "grid" in s:
                g = s["grid"][j]
                assert abs(g["hits"]/g["n"]-score)<1e-7
                assert g["within"] == g["hits"]+g["cross"]
                assert g["current"]+g["old"]+g["future"] == g["cross"]
                diag = dict(within=100*g["within"]/g["n"], gap=100*g["cross"]/g["n"],
                            to_current=100*g["current"]/g["n"], to_past=100*g["old"]/g["n"],
                            to_future=100*g["future"]/g["n"])
            matrix.append(dict(**cell,**diag))
    return r, matrix, by_stage


def compare(here, previous, current, steps):
    plan, dst = load(here/"plan.json"), here/"results"
    arch = here.parent/previous/"results"
    records, matrix, stages, pairs, summary, agreements = [], [], [], [], [], []
    keys = None
    assert len(plan["jobs"]) == len(plan["baseline"]) == 4
    for i,index in enumerate(plan["baseline"]):
        job = plan["jobs"][i]
        old, new = load(arch/f"run-{index}.json"), load(dst/f"run-{i}.json")
        assert job==new["job"]==old["job"] and old["info"]==new["info"]
        assert old["rule"]==new["rule"]==plan["rules"][i]
        assert all(t["steps"]==steps and t["epochs"]==plan["epochs"] for data in (old,new) for t in data["stages"])
        for src,record,path in (("archive",old,f"../{previous}/results/run-{index}.json"),(current,new,f"results/run-{i}.json")):
            r,grid,series = rows(record,src,path)
            records.append(r)
            matrix.extend(grid)
            stages.extend(series)
            keys = list(accuracy(record))
        agreements.append(dict(seed=job[3],rule=new["rule"],
                               first_delta=records[-1]["first"]-records[-2]["first"],
                               recipe=new["recipe"]))
    seeds = sorted({r["seed"] for r in records})
    assert len(seeds)==2
    table = {(r["setting"],r["rule"],r["seed"]):r for r in records}
    assert len(table)==8
    conditions = [("archive","reference"),("archive","rms"),(current,"reference"),(current,"rms")]
    for label, pos, neg in (("reference_shift",2,0),("rms_shift",3,1),("head_to_head",3,2),("previous_pair",1,0)):
        for seed in seeds:
            new = table[(*conditions[pos],seed)]
            old = table[(*conditions[neg],seed)]
            pairs.append(dict(contrast=label,seed=seed,**{k:new[k]-old[k] for k in keys}))
    for setting, rule in conditions:
        group = [table[(setting,rule,s)] for s in seeds]
        summary.append(dict(contrast=setting+"_"+rule,n=len(group),**{k:mean(q[k] for q in group) for k in keys},AP_sd=stdev(q["AP"] for q in group)))
    for label in ("reference_shift","rms_shift","head_to_head","previous_pair"):
        group = [x for x in pairs if x["contrast"]==label]
        summary.append(dict(contrast=label,n=len(group),**{k:mean(q[k] for q in group) for k in keys},AP_sd=stdev(q["AP"] for q in group)))
    review = {s["contrast"]:s for s in summary}
    effect = review["head_to_head"]
    consistent = all(min(x["AP"],x["old"])>0 for x in pairs if x["contrast"]=="head_to_head")
    gate = consistent and effect["AP"]>=plan["ap_gain"] and min(effect["learn"],effect["last"])>=-plan["tolerance"]
    out = dict(development_only=True, paired_seeds=seeds, diagnostics=agreements,
               consistent=consistent, screen=gate, effect=effect, reference_shift=review["reference_shift"],
               rms_shift=review["rms_shift"], formal_authorized_by_screen=False)
    if plan["jobs"][0][0] == 1:
        checks = []
        for i in (0,2):
            a,b = [load(dst/f"run-{j}.json") for j in (i,i+1)]
            checks.append(all(x["stored_groups"]==y["stored_groups"] for x,y in zip(a["stages"],b["stages"],strict=True)))
        out.update(same_reservoir_group_counts=checks, same_first_scores=[abs(r["first_delta"])<1e-6 for r in agreements])
    for name,data in (("runs",records),("matrix",matrix),("stages",stages),("pairs",pairs),("summary",summary)):
        write(dst,name,data)
    (dst/"decision.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for s in summary:
        print(s["contrast"],*[f"{s[k]:.3f}" for k in ("AP","AF","old","last","learn","first","end_loss")])
    print("screen",gate)
    return out
