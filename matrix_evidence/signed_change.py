"""Separate the two signs at the same step size from their common shift."""
import csv
from pathlib import Path
from math import isclose
from statistics import mean

here=Path(__file__).resolve().parent


def load(v):
    p,=here.parent.glob("*_v"+str(v))
    with (p/"results"/"scores.csv").open() as f:
        return list(csv.DictReader(f))


def group(a):
    return tuple(a[k] for k in ("model","order","seed"))


def contrast():
    for zero,pos,neg in zip(load(276),load(314),load(318),strict=True):
        assert group(zero)==group(pos)==group(neg)
        for name in ("ap","learn","old","last","af","within_old","gap_old","old_to_last"):
            base,x,y=(float(q[name]) for q in (zero,pos,neg))
            sign=.5*(x-y)
            common=mean((x,y))-base
            assert isclose(sign+common,x-base,abs_tol=1.e-10)
            assert isclose(common-sign,y-base,abs_tol=1.e-10)
            yield dict(model=zero["model"],order=zero["order"],seed=zero["seed"],measure=name,
                       original=base,positive=x,negative=y,sign=sign,common=common,total=x-base)


if __name__=="__main__":
    rows=list(contrast())
    with (here/"signed_change.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})
    print(len(rows),"even and odd components")
