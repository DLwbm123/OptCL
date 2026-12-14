"""Recompute paired gates and percentile intervals using whole streams."""
from collections import defaultdict
import csv
from pathlib import Path
import random
import runpy
from statistics import mean

source = Path(__file__).resolve().parent.parent/"transfer_matrix_v166"/"analyze.py"
lib = runpy.run_path(str(source))
write, cfg, out = (lib[k] for k in ("write","cfg","out"))


def bootstrap():
    n = len(cfg["pairs"])
    opt = cfg["bootstrap"]
    rng = random.Random(opt["seed"])
    samples = [tuple(rng.choices(range(n),k=n)) for _ in range(opt["draws"])]
    groups = defaultdict(list)
    with (out/"effects.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] in (cfg["primary"],"joint"):
                groups[r["arm"],r["ref"]].append(r)
    table = []
    for (a,b), rows in groups.items():
        assert [[int(r["order"]),int(r["seed"])] for r in rows] == cfg["pairs"]
        for k in ("old","new","avg","af","t1","old_in","new_in","old_lost","new_lost",
                  "auroc","center","separation"):
            values = [float(r[k]) for r in rows]
            diffs = sorted(sum(map(values.__getitem__,indices))/n for indices in samples)
            lo, hi = int(.025*len(samples)), int(.975*len(samples))-1
            table.append(dict(arm=a,ref=b,metric=k,mean=round(mean(values),8),
                              low=round(diffs[lo],8),high=round(diffs[hi],8),
                              positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),
                              both_up=sum(float(r["old"])>0 and float(r["new"])>0 for r in rows)))
    write("intervals.csv",table)


if __name__ == "__main__":
    lib["main"]()
    bootstrap()
