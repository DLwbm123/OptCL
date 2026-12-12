"""Independent terminal consistency checks on official matrices and class counts."""
from pathlib import Path
import json
import numpy as np
import csv
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results"
sys.path.insert(0,str(ROOT.parent/"response_optimizer"))
from statistics_tools import collect, delta, interval, write_tables

COLUMNS = ("acc","aaa","af","old","last","plasticity","bwt")
read = lambda path: json.loads(path.read_text())


def check_terminal(group):
    correct, curves, matrix = {},{},{}
    for order,seed in group["pairs"]:
        classes = np.random.default_rng(order).permutation(100).reshape(10,10)
        for arm in group["arms"]:
            run = read(DATA/f"{seed}-{arm}.json")
            assert classes.tolist()==run["classes"]
            if arm=="frozen":
                assert all(m==run["matrices"]["unit"] for m in run["matrices"].values())
            if arm in ("fogo","lifted"):
                assert all(r["retained"]>0 for r in run["stages"])
            if arm not in ("frozen","adam","muon","fogo"):
                assert all(len(r["checks"])==15 for r in run["stages"])
            if arm in ("block","lifted","noold","dual","frame","total","still","static","coherent","paired","target","history","frontier","prior"):
                assert max(c["kkt"] for r in run["stages"] for c in r["checks"])<1.e-6
            if arm in ("dual","frame","total","hybrid","offline","static","coherent","paired","target","history","frontier","prior"):
                assert all(0.<=s["checks"][-1]["s"]<=1. for s in run["stages"])
                assert run["stages"][0]["checks"][-1]["s"]==0.
                assert all(s["standby"]>0 for s in run["stages"][1:])
            if arm=="frontier":
                assert all(s["checks"][-1]["duality_gap"]<1.e-7 for s in run["stages"][1:])
            if arm=="prior":
                assert max(c["excess_error"] for s in run["stages"] for c in s["checks"])<1.e-8
            if arm in ("profile","offline","hybrid"):
                schedule = read(ROOT.parent/"cifar100_schedule_v52/schedule.json")
                assert all([r["a"] for r in s["checks"]]==schedule[int(g>0)] for g,s in enumerate(run["stages"]))
            if arm in ("static","offline"):
                assert all(s["checks"][-1]["s"]==0.43400872001718477 for s in run["stages"][1:])
            if arm in ("frame","total","still"):
                assert max(c["sylvester"] for r in run["stages"][1:] for c in r["checks"])<1.e-8
            assert set(run["matrices"])==set(run["audit"])
            for h,s in run["audit"].items():
                name = f"{arm}/{h}"
                final = run["matrices"][h][-1]
                assert s["class_size"]==100
                counts = np.array(s["correct"])
                group_matrix = np.array(s["groups"])
                assert counts.shape==(100,) and counts.min()>=0 and counts.max()<=100
                assert group_matrix.shape==(10,10) and np.all(group_matrix.sum(1)==1000)
                np.testing.assert_allclose(counts[classes].mean(1),[r["seen"] for r in final],atol=1.e-8)
                np.testing.assert_allclose(100-group_matrix.diagonal()/10,[r["cross"] for r in final],atol=1.e-8)
                correct.setdefault(name,[]).append(counts)
                matrix.setdefault(name,[]).append(group_matrix)
                curves.setdefault(name,[]).append([[mean(v["seen"] for v in row),row[-1]["seen"],
                                                     row[0]["seen"]] for row in run["matrices"][h]])
    return {k:np.mean(v,axis=0) for k,v in correct.items()},curves,matrix


def evaluate(folder,group):
    pairs,arms = group["pairs"],group["arms"]
    m,c = collect(DATA,pairs,arms,official=True,transports=group["transports"])
    correct,curves,groups = check_terminal(group)
    h = "/"+group["head"]
    main = group["primary"]+h
    raw = group["primary"]+"/raw"
    comparisons = [(main,"fogo"+h,COLUMNS),(main,"fogo/raw",COLUMNS),
                   (raw,"fogo/raw",COLUMNS),(main,"adam/raw",COLUMNS),
                   (main,"frozen"+h,COLUMNS),(raw,"adam/raw",COLUMNS)]
    for method in arms:
        if method in ("frozen","lifted","fogo"):
            continue
        name = method+h
        if name in m and name!=main:
            comparisons.append((main,name,COLUMNS))
    for method in arms:
        if h!="/unit":
            comparisons.append((method+h,method+"/unit",COLUMNS))
    if h!="/unit":
        comparisons += [(group["primary"]+"/unit","fogo/unit",COLUMNS),
                        (group["primary"]+"/unit","profile/unit",COLUMNS)]
    if "lifted" in arms:
        comparisons += [("lifted"+h,"fogo"+h,COLUMNS),("lifted/raw","fogo/raw",COLUMNS)]
        if h!="/unit":
            comparisons.append(("lifted/unit","fogo/unit",COLUMNS))
        comparisons.append(("lifted"+h,"fogo/raw",COLUMNS))
    if "hybrid" in arms and "static" in arms:
        comparisons += [(k+h,"offline"+h,COLUMNS) for k in ("hybrid","static")]
    if "dual" in arms:
        comparisons += [("dual"+h,"block"+h,COLUMNS)] if main!="dual"+h else []
    if {"block","dual"}<=set(arms):
        # These two arms have the same committed path. Deployment cannot alter
        # any long-term coefficient, even on a shuffled test stream.
        for _,seed in pairs:
            rates = lambda arm:np.array([[r["a"] for r in stage["checks"]]
                                        for stage in read(DATA/f"{seed}-{arm}.json")["stages"]])
            for arm in ("dual","static","frontier"):
                if arm in arms:
                    np.testing.assert_allclose(rates("block"),rates(arm),rtol=0,atol=1.e-7)
    write_tables(DATA,pairs,m,c,comparisons,group["title"],stem=folder)
    out = DATA/folder
    with (out/"classes.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["original_class",*correct])
        for i in range(100):
            writer.writerow([i,*[f"{v[i]:.6f}" for v in correct.values()]])
    with (out/"trajectory.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","head","step","seen","new","first"])
        for name,series in curves.items():
            for i,nums in enumerate(np.mean(series,axis=0)):
                writer.writerow([*name.split("/"),i+1,*[f"{v:.6f}" for v in nums]])
    with (out/"competition.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["arm","head","true_task","predicted_task","pct"])
        for name,series in groups.items():
            for i,row in enumerate(np.mean(series,axis=0)/10.):
                for j,value in enumerate(row):
                    writer.writerow([*name.split("/"),i+1,j+1,f"{value:.6f}"])
    summary = {}
    for left,right,cols in comparisons:
        d = correct[left]-correct[right]
        by_class = dict(positive=int(sum(d>0)),negative=int(sum(d<0)),ties=int(sum(d==0)),
                        mean=float(d.mean()),median=float(np.median(d)))
        stats = {col:interval(delta(m,left,right,col)) for col in cols}
        assert abs(stats["acc"][0]-by_class["mean"])<1.e-7
        summary[left+" minus "+right] = dict(paired=stats,classes=by_class)
    (out/"paired.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    lock = read(ROOT/"lock.json")
    expected = {f"{seed}-{arm}.json" for g in lock["cohorts"].values()
                for order,seed in g["pairs"] for arm in g["arms"]}
    assert expected=={p.name for p in DATA.glob("??????-*.json")}
    for name,g in lock["cohorts"].items():
        evaluate(name,g)
