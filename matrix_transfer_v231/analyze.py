"""Report all current-only streams against matching archived development rows."""
from pathlib import Path
import sys
from statistics import mean
import math
import numpy as np
here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0,str(root))
from matrix_transfer_v231.study import read,validate
from matrix_stream_v229.analyze import write


def metrics(row,cells=None):
    tag = dict(model=row["model"],order=row["order"],seed=row["seed"],rule=row["rule"])
    n = len(row["stages"])
    assert n==10 and row["split"]=="development"
    a = {}
    for t,s in enumerate(row["stages"],1):
        assert s["stage"]==t and s["steps"]==540 and s["frozen"]==10*(t-1)
        assert len(s["total"])==t
        assert sum(s["total"])==t*500
        for j,(h,k,w,c) in enumerate(zip(s["hits"],s["total"],s["within"],s["groups"],strict=True),1):
            assert len(c)==t and 0<=h<=c[j-1]<=sum(c)==k==500 and h<=w<=k
            a[t,j] = h/5
            if cells is not None:
                cells.append(dict(**tag,stage=t,group=j,hits=h,within=w,n=k,to_current=c[-1]))
    older = mean(a[n,j] for j in range(1,n))
    within = mean(s["within"][:-1])/5
    return dict(ap=mean(a[n,j] for j in range(1,n+1)),old=older,
                af=mean(max(a[t,j] for t in range(j,n+1))-a[n,j] for j in range(1,n)),
                learn=mean(a[j,j] for j in range(1,n+1)),last=a[n,n],
                early=mean(a[n,j] for j in range(1,6)),first=a[n,1],initial=a[1,1],
                within_old=within,gap_old=within-older,within_last=s["within"][-1]/5,
                gap_last=s["within"][-1]/5-a[n,n],
                old_to_last=sum(r[-1] for r in s["groups"][:-1])/45,
                loss=mean(a[j,j]-a[n,j] for j in range(1,n)))


def report(directory):
    p = validate(directory)
    out = directory/"results"
    refs = root/"matrix_direction_attribution_v217"/"results"
    scores,checks,contrasts,cells,prev = [],[],[],[],[]
    for i,job in enumerate(p["jobs"]):
        v,m,j,o,seed = job
        r = read(out/f"run-{i}.json")
        assert r["device"]==7 and r["phase"]==v and r["job"]==job
        assert r["rule"]==p["rules"][i] and r["parameters"]==p["parameters"][i]
        assert r["order"]==o and r["seed"]==seed and r["model"]==p["models"][m]
        sequence = np.random.default_rng(o).permutation(100).reshape(10,10).tolist()
        assert r["sequence"]==sequence
        tag = dict(row=i,model=r["model"],order=o,seed=seed,rule=r["rule"])
        vals = metrics(r,cells)
        for t,s in enumerate(r["stages"],1):
            q = s["checks"]
            assert q["steps"]==q["min_steps"]==s["steps"]==540
            assert q["totals"]["count"]==q["blocks"]*540
            assert all(math.isfinite(z) for z in q["totals"].values())
            checks.append(dict(**tag,stage=t,**q["totals"]))
        scores.append(dict(**tag,**vals,seconds=r["elapsed"],peak=max(s["peak"] for s in r["stages"]),
                           history=max(s["state"] for s in r["stages"])))
        print(i,r["model"],r["rule"],o,{k:round(x,3) for k,x in vals.items() if k in
                                           ("ap","old","af","learn","last","early","gap_old")})
        older = [x for x in prev if x["job"]==job]
        if j<2:
            older.extend(read(refs/f"run-{idx}.json") for idx in (2*j+m,16+2*j+m))
        for ref in older:
            assert all(r[k]==ref[k] for k in ("model","order","seed","sequence","split"))
            assert all(a[k]==b[k] for a,b in zip(r["stages"],ref["stages"],strict=True)
                       for k in ("total","steps","nparam","frozen"))
            old = metrics(ref)
            contrasts.append(dict(**tag,against=ref["rule"],**{k:vals[k]-old[k] for k in vals}))
        link = p.get("first_task_pair",{}).get(str(i))
        if link is not None:
            assert r["job"]==prev[link]["job"]
            assert all(r["stages"][0][k]==prev[link]["stages"][0][k] for k in ("hits","within","groups"))
        prev.append(r)
    for name,rows in (("scores",scores),("checks",checks),("cells",cells),("contrasts",contrasts)):
        if rows:
            write(out,name,rows)
    return scores


if __name__=="__main__":
    from matrix_split_v230.geometry import readout
    report(here)
    readout(here)
