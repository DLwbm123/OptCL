"""Descriptive decomposition relative to the uninterrupted Adam control."""
from pathlib import Path
from statistics import mean
import csv
import sys

here = Path(__file__).resolve().parent
out = here / "results"
sys.path.insert(0, str(here.parent))
from matrix_validation_v365.analyze import write
from matrix_pair_v377.check import models, validate


def main():
    p = validate()
    with (out/"runs.csv").open() as f:
        raw = {(r["model"],int(r["order"]),int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    assert len(raw)==240
    rows, averages = [], []
    for m in models:
        for g,orders in [("all",range(4)), ("mixed",[-1])]:
            for k in (["ap","learn","old","end_loss","last"] if g=="all" else ["ap"]):
                block = []
                for s in p["seeds"]:
                    def score(a):
                        return mean(float(raw[m,o,s,a][k])for o in orders)
                    x,y,z = map(score,("identity","adam","fogo"))
                    block.append(dict(model=m,group=g,metric=k,seed=s,adam_fogo=y-z,
                                      identity_adam=x-y,identity_fogo=x-z))
                avg = {key:mean(r[key] for r in block) for key in ("adam_fogo","identity_adam","identity_fogo")}
                assert abs(avg["identity_fogo"]-avg["identity_adam"]-avg["adam_fogo"])<1e-8
                averages.append(dict(model=m,group=g,metric=k,**avg))
                rows.extend(block)
    write(out/"components.csv",averages)
    write(out/"components_by_seed.csv",rows)


if __name__=="__main__":
    main()
