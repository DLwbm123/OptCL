"""Descriptive identities on the registered outputs. No training or selection."""
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import math

dest=Path(__file__).resolve().parent/"results"
with (dest/"individual.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==96
pairs=sorted(set((v["order"],v["seed"]) for v in rows))
assert len(pairs)==6
values={(v["cl"],v["optimizer"],v["head"],(v["order"],v["seed"])):v for v in rows}
assert len(values)==len(rows)


def access(cl,method,head,pair,k):
    return float(values[cl,method,head,pair][k])


out=[]
for cl,comp,head in product(("EWC","DER++"),("Adam","Muon","FOGO"),("within","raw")):
    def get_delta(p,field,h=head):
        return access(cl,"OptCL",h,p,field)-access(cl,comp,h,p,field)
    for p in pairs:
        delta={key:get_delta(p,key) for key in ("acc","old","last","aaa","plasticity","bwt","af")}
        assert math.isclose(delta["acc"],delta["plasticity"]+.9*delta["bwt"],abs_tol=1e-7)
        assert math.isclose(delta["acc"],.9*delta["old"]+.1*delta["last"],abs_tol=1e-7)
        assert math.isclose(get_delta(p,"acc","within")-get_delta(p,"acc","raw"),
                            sum(sign*(access(cl,m,"within",p,"acc")-access(cl,m,"raw",p,"acc"))
                            for m,sign in (("OptCL",1),(comp,-1))),abs_tol=1e-7)
    def avg(field,h=head):
        return mean(get_delta(p,field,h) for p in pairs)
    def count(field,sign=1):
        return sum(sign*get_delta(p,field)>1e-9 for p in pairs)
    out.append(dict(cl=cl,head=head,reference=comp,n=len(pairs),
                    delta_AP=avg("acc"),delta_current=avg("plasticity"),
                    delta_BWT_times_09=.9*avg("bwt"),delta_AF=avg("af"),
                    delta_old_times_09=.9*avg("old"),delta_last_times_01=.1*avg("last"),
                    delta_AAA=avg("aaa"),higher_AP=count("acc"),lower_AF=count("af",-1),
                    higher_old=count("old"),higher_current=count("plasticity"),higher_last=count("last"),
                    within_minus_raw_gap=avg("acc","within")-avg("acc","raw")))
with (dest/"explanation.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
print("72 paired identities, 12 descriptive comparisons")
