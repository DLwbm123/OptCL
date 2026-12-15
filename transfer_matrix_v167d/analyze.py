from pathlib import Path
import csv,json
from statistics import mean
import runpy

root = Path(__file__).resolve().parent.parent
runpy.run_path(str(root/"transfer_matrix_v167"/"analyze.py"),run_name="__main__")
runpy.run_path(str(root/"transfer_matrix_v167"/"plot.py"),run_name="__main__")

cfg = json.loads(Path("lock.json").read_text())
out = Path("results")
rows = []
for order,seed in cfg["pairs"]:
    x = json.loads((out/f"pair-{order}.json").read_text())
    for arm,r in x["arms"].items():
        rows.append(dict(order=order,seed=seed,arm=arm,**r["counterfactual"],
                         initial_weak=x["moments"]["0"]["weak"],**r["action"]["fresh"]))
with (out/"counterfactual.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for arm in cfg["arms"]:
    block = [r for r in rows if r["arm"]==arm]
    print(arm,*(round(mean(r[k] for r in block),4) for k in (
        "active","cosine","centered_old","centered_new","centered_avg","old_offset","new_offset","separation")))
