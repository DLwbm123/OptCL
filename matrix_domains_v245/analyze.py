"""Pair each four-domain stream with the archived results on exactly those images."""
from pathlib import Path
import sys
import math
from statistics import mean
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.study import validate,read,source,root
from matrix_stream_v229.analyze import write
from matrix_split_v230.geometry import readout


def score(r):
    x = {}
    assert r["split"]=="decision" and r["phase"]==4 and len(r["stages"])==4
    tasks = {"art_painting":11,"photo":9,"cartoon":12,"sketch":20}
    for t,s in enumerate(r["stages"],1):
        assert s["steps"]==tasks[r["sequence"][t-1]]*15 and s["stage"]==t
        assert len(s["hits"])==len(s["total"])==t
        for j,(h,n) in enumerate(zip(s["hits"],s["total"],strict=True),1):
            assert 0<=h<=n==r["stages"][-1]["total"][j-1] and n>0
            x[t,j] = 100*h/n
    return dict(ap=mean(x[4,j] for j in range(1,5)),old=mean(x[4,j] for j in range(1,4)),
                af=mean(max(x[t,j] for t in range(j,5))-x[4,j] for j in range(1,4)),
                learn=mean(x[j,j] for j in range(1,5)),last=x[4,4],first=x[4,1],
                end_loss=mean(x[j,j]-x[4,j] for j in range(1,4)))


def report(directory):
    p = validate(directory)
    out = directory/"results"
    runs,contrasts,cells,checks,allrows = [],[],[],[],[]
    for i,job in enumerate(p["jobs"]):
        r = read(out/f"run-{i}.json")
        assert r["job"]==job and r["device"]==7 and r["version"]==p["version"]
        assert r["parameters"]==p["parameters"][i] and r["rule"]==p["rules"][i]
        ph,m,j,o,seed = job
        tag = dict(row=i,model=r["model"],order=o,seed=seed,rule=r["rule"])
        s = score(r)
        runs.append(dict(**tag,**s,steps=sum(t["steps"] for t in r["stages"]),seconds=r["elapsed"],
                         history=max(t["state"] for t in r["stages"]),peak=max(t["peak"] for t in r["stages"])))
        ref = read(source/"results"/f"run-4-{m}-{j}-99.json")
        direct = read(root/"matrix_dual_transfer_v210"/"results"/f"run-{2*j+m}.json")
        for t,a in enumerate(r["stages"],1):
            q = a["checks"]
            assert q["steps"]==q["min_steps"]==a["steps"] and q["blocks"]==(21,52)[m]
            assert q["totals"]["count"]==q["blocks"]*q["steps"]
            assert all(math.isfinite(v) for v in q["totals"].values())
            checks.append(dict(**tag,stage=t,**q["totals"]))
            for k,(n,h) in enumerate(zip(a["total"],a["hits"],strict=True)):
                cells.append(dict(**tag,stage=t,domain=r["sequence"][k],hits=h,total=n))
        previous = [(q["rule"],q) for q in allrows if r["job"]==q["job"]]
        for name,other in [("FOGO",ref),("v209",direct),*previous]:
            assert all(r[k]==other[k] for k in ("model","seed","order","split","sequence"))
            assert all(a[k]==b[k] for a,b in zip(r["stages"],other["stages"],strict=True)
                       for k in ("nparam","total","steps"))
            v = score(other)
            contrasts.append(dict(**tag,against=name,**{k:s[k]-v[k] for k in v}))
        pair = p.get("first_task_pair",{}).get(str(i))
        if pair is not None:
            assert r["stages"][0]["hits"]==allrows[pair]["stages"][0]["hits"]
        allrows.append(r)
        print(i,r["model"],r["rule"],{k:round(v,3) for k,v in s.items()})
    for key,rows in [("scores",runs),("contrasts",contrasts),("cells",cells),("checks",checks)]:
        write(out,key,rows)
    readout(directory)


if __name__=="__main__":
    report(here)
