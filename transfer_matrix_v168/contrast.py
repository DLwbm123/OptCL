"""Pair only equal development streams. Each contrast is left arm minus reference."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json
from analyze import table,out
from diagnose import read


def paired(n,a,n0,b,model="transformer"):
    def arm(phase,idx):
        data={}
        for row in read("streams",phase):
            if row["model"]!=model or int(row["arm"])!=idx:
                continue
            p=(row["order"],row["seed"])
            assert p not in data
            data[p]=row
        return data
    x,y=arm(n,a),arm(n0,b)
    assert x.keys()==y.keys() and x
    result=[]
    for p in sorted(x):
        i,j=x[p],y[p]
        assert i["gpu"]==j["gpu"] and i["pair"]==j["pair"]
        def first(no,index):
            group=[r for r in read("cells",no) if r["model"]==model and int(r["arm"])==index
                   and (r["order"],r["seed"])==p and int(r["stage"])==1]
            assert len(group)==1
            return float(group[0]["seen"])
        l,r=first(n,a),first(n0,b)
        if 99 not in (a,b):
            assert abs(l-r)<1e-8
        metadata=("model","arm","pair","order","seed","gpu")
        d={k:float(i[k])-float(j[k]) for k in i if k not in metadata}
        result.append(dict(model=model,phase=n,arm=a,reference_phase=n0,ref=b,
                           pair=i["pair"],order=p[0],seed=p[1],start=l-r,**d))
    return result


def summary(rows):
    keys=list(rows[0])
    fixed=keys[:5]
    fields=keys[keys.index("start"):]
    return dict(**{k:rows[0][k] for k in fixed},n=len(rows),
                **{k:mean(r[k] for r in rows) for k in fields},
                **{k+"_wins":sum(1 for r in rows if r[k]*(-1 if k=="af" else 1)>1e-7)
                   for k in ("acc","old","early","within","af","plastic","last")})


def contrasts(n):
    config=json.loads(Path(f"phase{n}.json").read_text())
    streams=read("streams",n)
    rows=[]
    avg=[]
    for m,a in sorted(set((r["model"],int(r["arm"])) for r in streams)):
        for k,b in config["compare"]:
            if (k,b)==(n,a):
                continue
            if k==n and not any(r["model"]==m and int(r["arm"])==b for r in streams):
                continue
            if k!=n and not any(r["model"]==m and int(r["arm"])==b for r in read("streams",k)):
                continue
            delta=paired(n,a,k,b,m)
            rows+=delta
            avg.append(summary(delta))
    table(out/f"paired-{n}.csv",rows)
    table(out/f"effects-{n}.csv",avg)
    return avg


if __name__=="__main__":
    for p in sorted(out.glob("streams-[1-9]*.csv")):
        contrasts(int(p.stem.split("-")[-1]))
