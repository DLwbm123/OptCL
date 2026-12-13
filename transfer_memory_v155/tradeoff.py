"""Descriptive sensitivity, computed after the frozen evaluation. No choices are changed."""
import csv
from statistics import mean
from pathlib import Path

out=Path(__file__).resolve().parent/"results"
eps=1.e-8


def rows(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name,table):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(table)


def segment(points,name,refs):
    """Weights on old accuracy where one affine utility is at least every reference."""
    lo,hi=0.,1.
    x,y=points[name]
    for key in refs:
        a,b=points[key]
        start=y-b
        slope=x-a-start
        if abs(slope)<=eps and start< -eps:
            return None,None
        if slope>eps:
            lo=max(lo,-start/slope)
        if slope< -eps:
            hi=min(hi,-start/slope)
        if lo>hi+eps:
            return None,None
    return max(0.,lo),min(1.,hi)


def describe():
    data=rows("paired")
    order=list(dict.fromkeys(r["arm"] for r in data))
    records=[]
    domains=["kind","order"]
    sets=[("all","all",data)]
    for k in domains:
        for level in sorted({r[k] for r in data}):
            sets.append((k,level,[r for r in data if r[k]==level]))
    points={}
    for d,group,selected in sets:
        for a in order:
            part=[r for r in selected if r["arm"]==a]
            old=[float(r["delta_old"]) for r in part]
            new=[float(r["delta_new"]) for r in part]
            bal=[(x+y)/2 for x,y in zip(old,new)]
            if d=="all":
                points[a]=(mean(old),mean(new))
            records.append(dict(domain=d,group=group,arm=a,n=len(part),
                mean_old=mean(old),mean_new=mean(new),mean_balanced=mean(bal),
                worst_old=min(old),worst_new=min(new),worst_balanced=min(bal),
                both_up=sum(min(x,y)>eps for x,y in zip(old,new)),
                neither_down=sum(min(x,y)>=-eps for x,y in zip(old,new)),
                balanced_up=sum(v>eps for v in bal),
                balanced_equal=sum(abs(v)<=eps for v in bal),
                balanced_down=sum(v< -eps for v in bal)))
    result=[]
    for a in order:
        for name,ref in (("base",["base"]),("fixed",["fixed"]),("maximin",["maximin"]),
                         ("all",order)):
            lo,hi=segment(points,a,ref)
            for w in (0.,.25,.5,.75,1.):
                def u(k):
                    return w*points[k][0]+(1-w)*points[k][1]
                assert (u(a)>=max(map(u,ref))-eps)==(lo is not None and lo-eps<=w<=hi+eps)
            result.append(dict(arm=a,reference=name,nonempty=lo is not None,lower=lo,upper=hi))
    shared=[]
    for i in range(1,10):
        def one(arm):
            return next(r for r in rows("solver") if r["arm"]==arm and int(r["i"])==i)
        block={r["arm"]:r for r in data if int(r["i"])==i}
        def gain(arm,metric):
            return float(block[arm][metric])
        cur=one("split")
        outside=one("memory")
        shared.append(dict(i=i,kind=cur["kind"],order=cur["order"],
            split_fraction_proxy=float(cur["fraction_proxy"]),
            split_fraction_memory=float(cur["fraction_memory"]),
            memory_fraction_proxy=float(outside["fraction_proxy"]),
            memory_fraction_memory=float(outside["fraction_memory"]),
            extra_target_gain=gain("memory","target_gain")-gain("split","target_gain"),
            extra_old_within=gain("memory","old_within")-gain("split","old_within"),
            extra_new=gain("memory","new")-gain("split","new")))
    save("tradeoff",records)
    save("weights",result)
    save("complement",shared)


if __name__=="__main__":
    describe()
