"""Factor comparisons and recovery diagnostics. These read complete development summaries."""
import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
from analyze import table

root=Path("results")


def read(name,n=0):
    with (root/f"{name}-{n}.csv").open() as f:
        return list(csv.DictReader(f))


def key(row):
    return (row["model"],int(row["arm"]),int(row["pair"]))


def reduce(rows,groups,metrics):
    by=defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in groups)].append(r)
    for g,points in sorted(by.items()):
        yield dict(zip(groups,g),n=len(points),**{k:mean(float(x[k]) for x in points) for k in metrics if points[0][k]})


def contrasts():
    cols="acc af old early first plastic last aaa within competition to_last first_drop first_local first_cross later_drop later_local later_cross".split()
    arms=defaultdict(dict)
    for r in read("streams"):
        m,a,p=key(r)
        if m=="transformer":
            arms[p][a]=r
    assert len(arms)==2 and all(set(r)==set(range(5)) for r in arms.values())
    avg=[]
    for p,group in sorted(arms.items()):
        for name,coefs in [("matrix_only",[-1,1,0,0,0]),("aux_only",[-1,0,1,0,0]),
                           ("joint",[-1,0,0,1,0]),("matrix_effect",[-.5,.5,-.5,.5,0]),
                           ("aux_effect",[-.5,-.5,.5,.5,0]),("interaction",[1,-1,-1,1,0]),
                           ("random_minus_native",[-1,0,0,0,1])]:
            avg.append(dict(pair=p,contrast=name,**{k:sum(c*float(group[a][k]) for a,c in enumerate(coefs)) for k in cols}))
    table(root/"factors.csv",avg)
    table(root/"factor-means.csv",list(reduce(avg,["contrast"],cols)))


def details(n=0):
    for name,g,fields in [
        ("restore","stage group","old within new new_local d_old d_within d_new d_new_local"),
        ("feature","stage index","cos cka"),
        ("coverage","stage group","param_norm move relative projected random gradient grad_random"),
        ("steps","stage","path energy share positive signed")]:
        if not (root/f"{name}-{n}.csv").exists():
            continue
        data=list(reduce(read(name,n),["model","arm"]+g.split(),fields.split()))
        table(root/f"{name}-means-{n}.csv",data)
    flow=defaultdict(list)
    for row in read("cells",n):
        m,a,p=key(row)
        i,t=int(row["stage"]),int(row["task"])
        if t<=5:
            flow[m,a,p,t,i]=[float(row[k]) for k in ["seen","within"]]
    rows=[]
    for m,a,p in sorted(set(k[:3] for k in flow)):
        for h in range(6):
            seen,within=map(mean,zip(*(flow[m,a,p,t,t+h] for t in range(1,6))))
            rows.append(dict(model=m,arm=a,pair=p,lag=h,seen=seen,within=within,gap=within-seen))
    table(root/f"lag-{n}.csv",rows)


if __name__=="__main__":
    contrasts()
    for p in sorted(root.glob("streams-[0-9]*.csv")):
        details(int(p.stem.split("-")[-1]))
