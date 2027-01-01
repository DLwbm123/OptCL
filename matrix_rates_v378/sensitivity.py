"""Secondary sensitivity to calibration seeds, recomputed from integer CSV cells."""
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
out=here/"results"
sys.path.insert(0,str(here.parent))
from matrix_rates_v378.check import rates, arms, models, views
from matrix_validation_v365.analyze import write


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def main():
    p=json.loads((here/"plan.json").read_text())
    selection=json.loads((out/"selection.json").read_text())
    selected={(r["model"],r["arm"],r["constraint"]):(r["view"],r["rate"])
              for r in selection["choices"] if r["source"]=="seq"}
    stage={}
    for r in read("counts.csv"):
        i=int(r["row"])
        j=int(r["stage"])
        n,h=int(r["n"]),int(r["hits"])
        assert 0<=h<=n
        key=(i,r["view"],j,r["domain"])
        assert key not in stage
        stage[key]=Fraction(100*h,n)
    assert len(stage)==22176
    # Recompute AP and learning from domain and stage identifiers.
    result={}
    for i,(part,m,o,s,a,l) in enumerate(p["jobs"]):
        if o<0:
            continue
        names=p["orders"][o]
        for v in views:
            y=[stage[i,v,4,d] for d in names]
            z=[stage[i,v,j+1,d] for j,d in enumerate(names)]
            k=(part,m,o,s,a,v,l)
            result[k]=dict(ap=sum(y)/4,learn=sum(z)/4,old=sum(y[:3])/3,last=y[-1],
                           drop=(sum(z[:3])-sum(y[:3]))/3)
    assert len(result)==1584
    rows=[]
    per_method=[]
    for num in (3,2,1):
        for subset in combinations(p["cal"],num):
            subset_key="-".join(map(str,subset))
            for policy in ("raw","any"):
                delta_by_seed=defaultdict(list)
                for m in models:
                    choices={}
                    for a in arms:
                        pool=views if policy=="any" else ("raw",)
                        grid={(v,l):sum(result["cal",m,o,s,a,v,l]["ap"] for s in subset for o in range(4)) /
                              (4*num) for v in pool for l in range(3)}
                        choices[a]=max(grid,key=grid.get)
                        if num==3:
                            assert selected[m,a,policy]==choices[a]
                    for s in p["seeds"]:
                        def avg(a,metric):
                            v,l=choices[a]
                            return sum(result["decision",m,o,s,a,v,l][metric] for o in range(4))/4
                        delta_by_seed[s].append(avg("identity","ap")-avg("adam","ap"))
                    def row(a):
                        v,l=choices[a]
                        def metric(k):
                            return float(sum(result["decision",m,o,s,a,v,l][k]
                                             for s in p["seeds"] for o in range(4))/32)
                        return dict(n_cal=num,seeds=subset_key,policy=policy,model=m,arm=a,view=v,lr=rates[l],
                                    **{name:metric(name) for name in ("ap","learn","old","last","drop")})
                    per_method.extend(row(a) for a in arms)
                diffs=[sum(delta_by_seed[s])/2 for s in p["seeds"]]
                if policy=="raw" and num==3:
                    primary=json.loads((out/"decision.json").read_text())["primary"]
                    assert abs(float(sum(diffs)/8)-primary["delta"])<1e-9
                    pvalue=sum(abs(sum(t*j for t,j in zip(signs,diffs)))>=abs(sum(diffs))
                               for signs in product([-1,1],repeat=8))/256
                    assert abs(pvalue-primary["p"])<1e-9
                rows.append(dict(n_cal=num,seeds=subset_key,policy=policy,
                                 delta=float(sum(diffs)/8),wins=sum(x>0 for x in diffs)))
    write(out/"calibration_sensitivity.csv",rows)
    write(out/"calibration_choices.csv",per_method)
    print("verified the mean, choices and exact randomization test using integer denominators")


if __name__=="__main__":
    main()
