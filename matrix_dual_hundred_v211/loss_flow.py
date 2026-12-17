"""Telescoping evaluation-only accounting for the matched v210 training streams."""
import csv
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
source=here.parent/"matrix_dual_transfer_v210"
prior=here.parent/"transfer_matrix_v169"
out=here/"results"


def read(p):
    return json.loads(p.read_text())


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def account(s):
    n=len(s)
    x={(t,j):100*v/r["total"][j] for t,r in enumerate(s) for j,v in enumerate(r["hits"])}
    assert len(x)==n*(n+1)//2
    first=mean(x[j,j] for j in range(n))
    # Include 0 for the last task. All three terms have AP's denominator.
    switch=sum(x[j,j]-x[j+1,j] for j in range(n-1))/n
    later=sum(x[j+1,j]-x[n-1,j] for j in range(n-1))/n
    final=mean(x[n-1,j] for j in range(n))
    assert abs(first-switch-later-final)<1.e-8
    within=mean(s[j]["within"][j]/5. for j in range(n)) if n==10 else None
    return dict(learn=first,switch_loss=switch,later_loss=later,ap=final,
                within_at_learn=within,competition_at_learn=within-first if within is not None else None)


def run():
    assert (source/"results"/"decision.json").is_file()
    plan=read(source/"plan.json")
    rows,diffs,summary=[],[],[]
    baseline=list(csv.DictReader((source/"results"/"archive-runs.csv").open()))
    for i,(p,m,j,o,seed) in enumerate(plan["jobs"]):
        if plan["rules"][i]!="full":
            continue
        x=read(source/"results"/f"run-{i}.json")
        z=dict(phase=p,model=plan["models"][m],order=o,seed=seed)
        stats={}
        for name,k in (("FOGO",99),("v168",1),("v169",4),("v209",None)):
            r=x if k is None else read(prior/"results"/f"run-{p}-{m}-{j}-{k}.json")
            assert x["sequence"]==r["sequence"] and all(r[t]==v for t,v in z.items())
            stats[name]=a=account(r["stages"])
            b,=[row for row in baseline if row["role"]==name and all(row[t]==str(v) for t,v in z.items())]
            assert all(abs(a[k]-float(b[k]))<1.e-6 for k in ("ap","learn"))
            rows.append(dict(**z,role=name,**a))
        for k in ("v168","FOGO"):
            a,b=stats["v209"],stats[k]
            diff={v:a[v]-b[v] if a[v] is not None else None for v in a}
            assert abs(diff["ap"]-(diff["learn"]-diff["switch_loss"]-diff["later_loss"]))<1.e-8
            diffs.append(dict(**z,role="v209_minus_"+k,**diff))
    for p in (4,5):
        for m in plan["models"]:
            for role in ("FOGO","v168","v169","v209","v209_minus_v168","v209_minus_FOGO"):
                cells=[r for r in rows+diffs if r["model"]==m and r["role"]==role and r["phase"]==p]
                assert len(cells)==4
                summary.append(dict(phase=p,model=m,role=role,n=4,
                                    **{k:mean(r[k] for r in cells) if cells[0][k] is not None else None for k in diff}))
    assert len(rows)==64 and len(diffs)==32
    out.mkdir(exist_ok=True)
    for name,z in (("timing",summary),("timing-runs",rows),("timing-pairs",diffs)):
        save(name,z)


if __name__=="__main__":
    run()
