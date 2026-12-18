"""Post-protocol diagnostic. Keep the same early groups at every age, do not select models."""
from pathlib import Path
from statistics import mean
import csv
import json

here = Path(__file__).resolve().parent


def aggregate(runs,groups=5):
    n = len(runs[0]["stages"])
    assert n==10 and all(len(r["stages"])==n for r in runs)
    assert len({r["job"][3] for r in runs})==len(runs)
    assert len({r["rule"] for r in runs})==1
    sequence = []
    for age in range(n-groups+1):
        sample = []
        for r in runs:
            for j in range(groups):
                s = r["stages"][j+age]
                g = s["grid"][j]
                assert g["task"]==j+1 and g["n"]==500
                assert g["hits"]+g["cross"]==g["within"] and sum(g["predicted"])==g["n"]
                sample.append(dict(joint=g["hits"],within=g["within"],cross=g["cross"],
                                   lost_latest=g["current"],pred_latest=g["predicted"][j+age]))
        agg = {k:mean(x[k] for x in sample)/5 for k in sample[0]}
        sequence.append(dict(rule=runs[0]["rule"],seed=runs[0]["job"][3] if len(runs)==1 else "mean",
                             age=age,cells=len(sample),**agg))
    return sequence


def table(directory=here):
    out = directory/"results"
    src = directory.parent
    old,scale = src/"class_transfer_pair_v221",src/"class_hundred_radius_v225"
    cohorts = [(old,[0,2]),(old,[1,3]),(scale,[1,3])]+[(directory,[i,i+4]) for i in range(4)]
    assert all((p/"results"/f"run-{i}.json").is_file() for p,ids in cohorts for i in ids)
    result = []
    for p,ids in cohorts:
        runs = [json.loads((p/"results"/f"run-{i}.json").read_text()) for i in ids]
        for batch in ([runs[0]],[runs[1]],runs):
            result.extend(aggregate(batch))
    with (out/"age.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    return result


if __name__=="__main__":
    for row in table():
        if row["seed"]=="mean" and row["age"] in (0,1,5):
            print(row["rule"],row["age"],*[round(row[k],2) for k in ("joint","within","cross")])
