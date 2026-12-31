"""Rebuild scores from integers. The inferential unit is a seed, not an order."""
from pathlib import Path
import csv
import json
from collections import defaultdict
from itertools import product
from statistics import mean, stdev
import math
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_continuous_v361.analyze import score
from matrix_validation_v365.study import validate, order2, units, counts

out=here/"results"
serial=("ap","old","last","learn","end_loss","worst_old","old_learn","af",
        "photo_first","photo_final","photo_drop","micro","first")
stationary=("ap","micro","epoch1","epoch5","epoch10","worst")
tag=("group","order","seed","arm")
t4=2.7764451051977987


def getrow(i,job,d,version=365):
    model,o,seed,arm=job
    group=model if o else "mixed"
    domains=order2[::-1] if o==3 else order2
    assert d["version"]==version and d["job"]==job and d["row"]==i
    assert d["sequence"]==domains and d["split"]=="decision"
    assert math.isfinite(d["elapsed"]) and d["elapsed"]>0 and 0<=d["max_gram"]<.001
    assert d["tick"]==(780 if o else 750) and len(d["stages"])==4
    keys=dict(group=group,order=o,seed=seed,arm=arm)
    mat=[]
    cells=[]
    for j,s in enumerate(d["stages"]):
        tick=15*sum(units[x] for x in domains[:j+1]) if o else [50,250,500,750][j]
        assert s["tick"]==tick and s["epoch"]==(15 if o else [1,5,10,15][j])
        assert s["total"]==[counts[x] for x in domains[:(j+1 if o else 4)]]
        assert s["peak"]>0 and s["state"]>0
        mat.append([])
        for name,h,n in zip(domains[:len(s["total"])],s["hits"],s["total"],strict=True):
            assert type(h)==int and 0<=h<=n
            mat[-1].append(100*h/n)
            cells.append(dict(row=i,**keys,stage=j+1,epoch=s["epoch"],domain=name,
                              tick=tick,hits=h,n=n,accuracy=100*h/n))
    if o:
        r=score(mat)
        p=domains.index("photo")
        r.update(photo_first=mat[p][p], photo_final=mat[3][p],photo_drop=mat[p][p]-mat[3][p])
        assert abs(r["ap"]-.75*r["old"]-.25*r["last"])<1e-10
    else:
        r=dict(ap=mean(mat[-1]),epoch1=mean(mat[0]),epoch5=mean(mat[1]),
               epoch10=mean(mat[2]),worst=min(mat[-1]))
    r["micro"]=100*sum(d["stages"][-1]["hits"])/sum(d["stages"][-1]["total"])
    return dict(row=i,**keys,**r,elapsed=d["elapsed"],tick=d["tick"],
                peak_mib=max(st["peak"] for st in d["stages"])/2**20,
                final_state_mib=d["stages"][-1]["state"]/2**20,gram=d["max_gram"]),cells


def get(plan,partial=False,resultdir=out):
    seen={}
    cells=[]
    devices=set()
    for i,job in enumerate(plan["jobs"]):
        path=resultdir/f"run-{i}.json"
        if partial and not path.exists():
            continue
        d=json.loads(path.read_text())
        r,c=getrow(i,job,d,plan["version"])
        devices.add(d["device"])
        k=tuple(r[x] for x in tag)
        assert k not in seen
        seen[k]=r
        cells.extend(c)
    assert len(devices)<=1
    if not partial:
        assert len(seen)==len(plan["jobs"]) and len(list(resultdir.glob("run-*.json")))==len(seen)
        assert sum(r["tick"] for r in seen.values())==sum(780 if j[1] else 750 for j in plan["jobs"])
    return seen,cells


def metrics(group):
    return stationary if group=="mixed" else serial


def summaries(rows):
    sets=defaultdict(list)
    for (g,o,s,a),r in rows.items():
        sets[g,o,a].append(r)
        if o:
            sets[g,"both",a].append(r)
    out=[]
    for (g,o,a),rs in sets.items():
        result={k:mean(x[k] for x in rs) for k in (*metrics(g),"elapsed","peak_mib","final_state_mib")}
        out.append(dict(group=g,order=o,arm=a,seeds=len(set(x["seed"] for x in rs)),n=len(rs),**result))
    return out


def pair(rows,g,left,right,orders,seeds):
    paired=[]
    for seed in seeds:
        if any((g,o,seed,a) not in rows for o in orders for a in (left,right)):
            continue
        diff={}
        for k in metrics(g):
            diff[k]=mean(rows[g,o,seed,left][k]-rows[g,o,seed,right][k] for o in orders)
        paired.append(dict(group=g,order="both" if len(orders)>1 else orders[0],
                           candidate=left,control=right,seed=seed,**diff))
    return paired


def summarize_pairs(paired):
    assert len(paired)==5 and len({p["seed"] for p in paired})==5
    key={k:paired[0][k] for k in ("group","order","candidate","control")}
    stats=[]
    for k in metrics(key["group"]):
        x=[r[k] for r in paired]
        mu=mean(x)
        half=t4*stdev(x)/math.sqrt(5)
        p=sum(abs(sum(u*v for u,v in zip(x,sign)))>=abs(sum(x))-1e-10
              for sign in product((-1,1),repeat=5))/32
        stats.append(dict(**key,metric=k,n=5,delta=mu,lower=mu-half,upper=mu+half,
                          positive=sum(z>1e-10 for z in x),negative=sum(z< -1e-10 for z in x),
                          tie=sum(abs(z)<=1e-10 for z in x),two_sided_sign_flip=p))
    return stats


def compare(rows,seeds,comparisons):
    seed_rows=[]
    diffs=[]
    for g,pairs in comparisons.items():
        for a,b in pairs:
            for orders in ([(0,)] if g=="mixed" else [(2,3),(2,),(3,)]):
                pairs_seed=pair(rows,g,a,b,orders,seeds)
                diffs.extend(summarize_pairs(pairs_seed))
                seed_rows.extend(pairs_seed)
    return seed_rows,diffs


def decide(diffs):
    data={(r["group"],r["control"],r["metric"]):r for r in diffs
          if r["candidate"]=="window" and r["order"] in ("both",0)}
    def test(g,b):
        return (data[g,b,"ap"]["delta"]>0 and data[g,b,"old"]["delta"]>0
                and data[g,b,"last"]["delta"]>=-1)
    result={"reference":test("transformer","reset") and data["transformer","reset","ap"]["positive"]>=4,
            "stationary":data["mixed","none","ap"]["delta"]>=-.5,
            "transformer":test("transformer","none"),"cnn":test("cnn","none"),
            "accuracy":data["transformer","fresh1","ap"]["delta"]>=-1}
    result["advance"]=all(result.values())
    return result


def write(path,values):
    keys=list(dict.fromkeys(k for row in values for k in row))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def main():
    plan=validate()
    rows,cells=get(plan)
    assert len(rows)==120 and len(cells)==1320 and sum(x["tick"] for x in rows.values())==93000
    checks=json.loads((out/"math.json").read_text())
    assert checks["64"]["reset"]==checks["44"]["none"]==0 and checks["65"]["reset"]>0
    assert checks["45"]["none"]>0 and checks["entry_error"]<1e-4
    contrasts={
      "transformer":[("window",b) for b in ("reset","none","fresh1","carry01","adam")]+[("none","adam")],
      "cnn":[("window",b) for b in ("reset","none","adam")]+[("none","adam")],
      "mixed":[("window","none"),("window","adam"),("weak","none"),("window","weak"),("none","adam")]}
    seeds,diffs=compare(rows,plan["seeds"],contrasts)
    result=decide(diffs)
    write(out/"runs.csv",list(rows.values()))
    write(out/"counts.csv",cells)
    write(out/"summary.csv",summaries(rows))
    write(out/"seed_differences.csv",seeds)
    write(out/"contrasts.csv",diffs)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(len(rows),"complete",result)


if __name__=="__main__":
    main()
