"""A matched post-registration extension. No split or optimizer is selected here."""
from pathlib import Path
from statistics import mean
from itertools import product
import sys
import math

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "results"
sys.path.insert(0, str(ROOT.parent))
from cifar100_combinations_v102 import analyze as base

EXTRA = {"adam": "Adam"}
METHODS = {**EXTRA, **base.METHOD}


def history_checks():
    # The comparison includes the original three arms, not a new run of those arms.
    old = base.read(base.ROOT / "lock.json")
    new = base.read(ROOT / "lock.json")
    for key in old:
        if key not in ("arms", "version", "commit"):
            assert old[key] == new[key], key
    assert new["optimizer"] == dict(name="Adam", lr=2.5e-5, betas=[.9,.999], eps=1e-8, weight_decay=0)
    checks = 0
    for order, seed, cl in product(old["orders"], old["seeds"], base.CL):
        name = f"{order}-{seed}-{cl}-"
        ref = base.read(DEST / (name+"adam.json"))
        for orig in base.METHOD:
            other = base.read(base.DEST / (name+orig+".json"))
            assert other["classes"] == ref["classes"]
            assert [s["cl"] for s in other["stages"]] == [s["cl"] for s in ref["stages"]]
            checks += 10
    assert checks == 360


def versus_adam(individual, orders, pairs):
    table = []
    for head, cl in product(base.READOUTS, base.CL.values()):
        data = {(r["order"],r["seed"],r["optimizer"]):r for r in individual
                if r["head"] == head and r["cl"] == cl}
        for name, order in product(base.METHOD.values(), [*orders, "all"]):
            keys = [(o,s) for o,s,m in data if (order == "all" or o == order) and m == name]
            assert len(keys) == (6 if order == "all" else 2)
            row = dict(head=head,cl=cl,optimizer=name,order=order)
            for key in (*base.COLUMNS, "minutes", "mib"):
                row[key] = mean(data[o,s,name][key]-data[o,s,"Adam"][key] for o,s in keys)
            assert math.isclose(row["acc"],.9*row["old"]+.1*row["last"],abs_tol=1e-8)
            if name == "OptCL":
                check, = [r for r in pairs if r["head"] == head and r["cl"] == cl
                          and r["order"] == order and r["reference"] == "Adam"]
                assert all(abs(row[k]-check[k]) < 1e-8 for k in base.COLUMNS)
            table.append(row)
    return table


def analyze():
    prior, stages, orders = base.load()
    add, more, aligned = base.load(DEST,root=ROOT,methods=EXTRA)
    assert orders == aligned
    history_checks()
    individuals = prior+add
    trajectory = stages+more
    rows, paired = base.combine(individuals, orders, METHODS)
    gains = versus_adam(individuals, orders, paired)
    assert len(individuals) == 96 and len(trajectory) == 5280
    assert len(rows) == 16 and len(paired) == len(gains) == 48
    for key, data in (("individual",individuals),("stages",trajectory),("summary",rows),
                      ("paired",paired),("versus_adam",gains)):
        base.export(DEST/(key+".csv"), data)
    base.write_markdown(rows,paired,DEST,"EWC 与 DER++ 配合四种优化器的完整输出")
    lines = ["","## 每个优化器相对同设置 Adam 的差值","",
             "以下为三类序各两个种子的配对均差。AP、AAA、旧组、末组和当前越高越好，AF 越低越好。"
             "逐类序分解见 [versus_adam.csv](versus_adam.csv)。","",
             "|读出|CL|优化器|AP|AF|AAA|当前|旧九组|末组|分钟差|状态差 MiB|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in gains:
        if r["order"] == "all":
            vals = [f"{r[k]:+.2f}" for k in ("acc","af","aaa","plasticity","old","last","minutes","mib")]
            lines.append("|"+"|".join([r["head"],r["cl"],r["optimizer"],*vals])+"|")
    with (DEST / "tables.md").open("a") as f:
        f.write("\n".join(lines)+"\n")
    print("48 streams, 480 stages, 288000 updates, 5280 cells, 96 final audits, 360 history matches")
    for line in lines[6:]:
        print(line)


if __name__ == "__main__":
    analyze()
