"""Read completed, paired results once. No optimizer or image dataset is imported."""
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results"
sys.path.insert(0, str(ROOT.parent / "response_optimizer"))
from statistics_tools import recalculate, COLUMNS

READOUTS = ("within", "raw")
CL = {"ewc":"EWC","der":"DER++"}
METHOD = {"muon":"Muon","fogo":"FOGO","dual":"OptCL"}
ORDER = [f"{cl}-{algo}" for cl, algo in product(CL, METHOD)]
MIB = 2**20
BACKBONE = 11176512 * 4


def read(p):
    return json.loads(p.read_text())


def export(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_history(data, cl, method):
    stages = data["stages"]
    assert len(stages) == 10
    for t, stage in enumerate(stages, 1):
        state = stage["cl"]
        if cl == "ewc":
            assert state == dict(memory=2*BACKBONE, examples=min(9,t)*1024)
        else:
            assert state["memory"] == 500*(3*96*96*4 + 100*4 + 2*8)
            assert state["seen"] == t*75000 and state["filled"] == 500
            assert state["draws"] == (t-1)*600*32
            assert len(state["counts"]) == 100 and sum(state["counts"]) == 500
            assert min(state["counts"]) >= 0 and not any(state["counts"][10*t:])
            assert 500 <= state["writes"] <= state["seen"]
        assert (stage["codebook"] > 0) == (method == "fogo")
        assert stage["standby"] == ((BACKBONE + 10*513*4) if t > 1 and method == "dual" else 0)
        assert stage["raw_bytes"] == state["memory"] + stage["codebook"] + stage["standby"]
        assert stage["full_bytes"] == stage["raw_bytes"] + stage["readout_bytes"]
        assert stage["readout_bytes"] > 0 and stage["peak"] > stage["full_bytes"]
        assert all(0 < stage[k] < 85700 for k in ("core","readout","evaluate"))
        assert math.isclose(stage["train"],stage["core"] + stage["readout"],abs_tol=1.e-7)
        checks = stage["checks"]
        if method == "dual":
            assert len(checks) == 15 and max(e["kkt"] for e in checks) < 1.e-6
            assert all(len(e["a"]) == 3 and all(0 <= a <= 1 for a in e["a"]) for e in checks)
            assert 0 <= checks[-1]["s"] <= 1 and (t > 1 or checks[-1]["s"] == 0.)
        else:
            assert checks == []
    return [s["cl"] for s in stages]


def check_predictions(data, head, classes):
    triangle = data["matrices"][head]
    metrics = recalculate(triangle)
    for k, value in metrics.items():
        assert math.isclose(data["endpoints"][head][k], value, abs_tol=1.e-8)
    audit = data["audit"][head]
    assert audit["class_size"] == 100
    correct = np.array(audit["correct"])
    group = np.array(audit["groups"])
    assert correct.shape == (100,) and 0 <= correct.min() and correct.max() <= 100
    assert group.shape == (10,10) and (group >= 0).all() and (group.sum(1) == 1000).all()
    np.testing.assert_allclose(correct[classes].mean(1),[x["seen"] for x in triangle[-1]],atol=1.e-8)
    np.testing.assert_allclose(100-group.diagonal()/10,[x["cross"] for x in triangle[-1]],atol=1.e-8)
    assert (correct[classes].sum(1) <= group.diagonal()).all()
    return metrics


def load(folder=DEST, *, root=ROOT, methods=METHOD):
    cfg = read(root/"lock.json")
    assert cfg == read(folder/"lock.json")
    pairs = list(product(cfg["orders"],cfg["seeds"]))
    arms = [f"{cl}-{algo}" for cl,algo in product(CL, methods)]
    assert len(pairs) == 6 and len(set(pairs)) == 6 and set(cfg["arms"]) == set(arms)
    expected = {f"{o}-{s}-{k}.json" for o,s in pairs for k in arms}
    assert expected == {p.name for p in folder.glob("????-??????-*.json")}
    # Verify completion before opening any endpoint or matrix.
    runs = {k:read(folder/k) for k in sorted(expected)}
    assert all(len(v["stages"]) == 10 for v in runs.values())
    individual, course = [], []
    for o,s in pairs:
        classes = np.random.default_rng(o).permutation(100).reshape(10,10)
        shared = {}
        for arm in arms:
            data = runs[f"{o}-{s}-{arm}.json"]
            assert (data["order"],data["seed"],data["arm"]) == (o,s,arm)
            assert data["classes"] == classes.tolist()
            assert data["split"] == "official" and data["steps"] == 600
            assert data["train_per_task"] == 5000 and data["eval_per_task"] == 1000
            assert set(data["matrices"]) == set(data["endpoints"]) == set(data["audit"]) == set(READOUTS)
            cl, method = arm.split("-")
            history = check_history(data,cl,method)
            assert shared.setdefault(cl,history) == history
            stages = data["stages"]
            peak = max(r["peak"] for r in stages)/MIB
            for head in READOUTS:
                e = check_predictions(data,head,classes)
                key = dict(order=o,seed=s,cl=CL[cl],optimizer=methods[method],head=head)
                timed, stored = ("train","full_bytes") if head == "within" else ("core","raw_bytes")
                # Maximum carry-over at the nine actual transitions, never sum of separate peaks.
                at = max(stages[:-1],key=lambda x:x[stored])
                meta = dict(minutes=sum(r[timed] for r in stages)/60,mib=at[stored]/MIB,
                            peak_training_mib=peak,cl_mib=at["cl"]["memory"]/MIB,
                            codebook_mib=at["codebook"]/MIB,standby_mib=at["standby"]/MIB,
                            moments_mib=at["readout_bytes"]/MIB if head=="within" else 0.)
                individual.append(dict(**key,**e,**meta))
                for t,row in enumerate(data["matrices"][head],1):
                    for i,item in enumerate(row,1):
                        course.append(dict(**key,stage=t,group=i,**item))
    assert len(individual) == 12*len(arms) and len(course) == 660*len(arms)
    return individual, course, cfg["orders"]


def combine(individual,orders,methods=METHOD):
    aggregate, paired = [], []
    for head, cl in product(READOUTS, CL.values()):
        matches = {}
        for name in methods.values():
            r = {(v["order"],v["seed"]):v for v in individual
                 if (v["cl"],v["optimizer"],v["head"]) == (cl,name,head)}
            assert len(r) == 6 and len(set(v["mib"] for v in r.values())) == 1
            matches[name] = r
            row = dict(cl=cl,optimizer=name,head=head,streams=len(r))
            for col in (*COLUMNS,"minutes","mib","cl_mib","codebook_mib","standby_mib","moments_mib"):
                values = [v[col] for v in r.values()]
                row[col] = mean(values)
                if col in (*COLUMNS,"minutes"):
                    row[col+"_sd"] = stdev(values)
            row["peak_training_mib"] = max(v["peak_training_mib"] for v in r.values())
            aggregate.append(row)
        for against in (name for name in methods.values() if name != "OptCL"):
            l, r = matches["OptCL"], matches[against]
            assert l.keys() == r.keys()
            for o in [*orders,"all"]:
                keys = [k for k in l if k[0] == o or o=="all"]
                assert len(keys) == (6 if o=="all" else 2)
                deltas = {c:mean(l[k][c]-r[k][c] for k in keys)
                          for c in (*COLUMNS,"minutes","mib")}
                paired.append(dict(cl=cl,head=head,reference=against,order=o,**deltas))
    return aggregate, paired


def write_markdown(rows, paired, folder, title="三种优化器与两种持续学习方法的完整输出"):
    lines = ["# "+title,"",
             "统一读出 within 和实际分类头 raw 共用训练轨迹。ACC 即最终 AP，AF 为前九组平均遗忘。"
             "当前为十组首次学完时的准确率均值。所有准确率为百分数，差值为百分点。"
             "峰值为整场组合实验的训练进程分配峰值，不含评估，两个读出共用这一观测。",""]
    for h, label in (("within","共同统计读出"),("raw","原始训练头")):
        lines += [f"## {label}","", "|CL|优化器|AP ± SD|AF ± SD|AAA|当前|旧九组|末组|BWT|跨组错误|分钟|状态 MiB|峰值 MiB|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v in rows:
            if v["head"] != h:
                continue
            vals = [f"{v[k]:.2f} ± {v[k+'_sd']:.2f}" for k in ("acc","af")]
            vals += [f"{v[k]:.2f}" for k in ("aaa","plasticity","old","last","bwt","cross",
                                              "minutes","mib","peak_training_mib")]
            lines += [f"|{v['cl']}|{v['optimizer']}|"+"|".join(vals)+"|"]
        lines += ["","### 同类序配对差","",
                  "OptCL 减去对应对照。每个类序配套相同的两个随机种子，all 为三个类序的均差。","",
                  "|CL|对照|类序|AP|AF|AAA|当前|旧九组|末组|时间差 min|存储差 MiB|",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v in paired:
            if v["head"] != h:
                continue
            cols = ("acc","af","aaa","plasticity","old","last","minutes","mib")
            lines += [f"|{v['cl']}|{v['reference']}|{v['order']}|"+"|".join(f"{v[k]:+.2f}" for k in cols)+"|"]
        lines += [""]
    (folder/"tables.md").write_text("\n".join(lines).rstrip()+"\n")


if __name__ == "__main__":
    individuals, course, orders = load()
    rows, paired = combine(individuals,orders)
    for name, data in (("individual",individuals),("stages",course),("summary",rows),("paired",paired)):
        export(DEST/(name+".csv"),data)
    write_markdown(rows,paired,DEST)
    print("36 streams, 360 tasks, 216000 updates, 3960 score cells and 72 final audits verified")
    for row in rows:
        print(row["cl"],row["optimizer"],row["head"],*[f"{row[k]:.3f}" for k in
              ("acc","af","aaa","plasticity","last","minutes","mib")])
