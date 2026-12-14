"""Empirical retention floor. Mixing is across runs only, never tuned for deployment."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import csv
import json

out=Path("results")
lock=json.loads(Path("lock.json").read_text())
anchors=("base","integer_repair","joint_net","two","plain")
eps=lock["gate"]["eps"]


def frontier(pairs,value):
    # Linear objective with one lower bound. A vertex uses at most two anchors.
    choices=[(n,o,a,a,1.) for a,(o,n) in pairs.items() if o>=value-eps]
    for (a,(oa,na)),(b,(ob,nb)) in combinations(pairs.items(),2):
        if min(oa,ob)+eps<value<max(oa,ob)-eps:
            w=(value-ob)/(oa-ob)
            choices.append((w*na+(1-w)*nb,value,a,b,w))
    if not choices:
        return None
    best=max(choices)
    n,o,a,b,w=best
    assert o>=value-eps and abs(w*pairs[a][0]+(1-w)*pairs[b][0]-o)<eps
    return best


def interval(pairs,x,y):
    # All weights p where p*x+(1-p)*y weakly dominates every reference.
    left,right=0.,1.
    for u,v in pairs.values():
        a=x-u
        b=y-v
        if abs(a-b)<=eps:
            if b<-eps:
                return None,None
        elif a>b:
            left=max(left,-b/(a-b))
        else:
            right=min(right,-b/(a-b))
    if left>right+eps:
        return None,None
    p=(left+right)/2
    assert all(p*(x-u)+(1-p)*(y-v)>=-eps for u,v in pairs.values())
    return left,right


def summarize(src,save_as,config):
    with (src/"streams.csv").open() as f:
        scores={(r["kind"],int(r["order"]),r["arm"]):(float(r["old"]),float(r["new"]))
                for r in csv.DictReader(f)}
    report=[]
    kinds=config["settings"]
    for group,m in (("vision",kinds[:2]),*((k,[k]) for k in kinds)):
        def xy(name):
            return [tuple(mean(scores[k,o,name][j] for k in m) for j in range(2)) for o,s in config["pairs"]]
        def center(values):
            return tuple(map(mean,zip(*values)))
        ref={key:center(xy(key)) for key in anchors}
        for x,y in ref.values():
            assert frontier(ref,x)[0]>=y-eps
        for arm in config["plans"]:
            pts=xy(arm)
            x,y=center(pts)
            match=frontier(ref,x)
            cost,perf=ref["plain"]
            diff=[(u-p,v-q) for (u,v),(p,q) in zip(pts,xy("plain"))]
            left,right=interval(ref,x,y)
            n,o,a,b,w=match if match else (None,)*5
            report.append(dict(group=group,arm=arm,old=x,new=y,first=a,second=b,p_first=w,ref_old=o,ref_new=n,
                above_new=y-n if match else None,above_old_bound=x-max(p for p,q in ref.values()),
                min_weight=left,max_weight=right,equal_advantage=(x+y-max(p+q for p,q in ref.values()))/2,
                delta_old=x-cost,delta_new=y-perf,
                both_up=sum(p>eps and q>eps for p,q in diff),
                live=sum(min(p,q)>=-eps and max(p,q)>eps for p,q in diff),
                trade=sum(min(p,q)<-eps and max(p,q)>eps for p,q in diff),
                dead=sum(max(p,q)<=eps and min(p,q)<-eps for p,q in diff),
                tie=sum(max(abs(p),abs(q))<=eps for p,q in diff)))
            assert sum(report[-1][key] for key in ("live","trade","dead","tie"))==len(pts)
    with (out/save_as).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(report)


if __name__=="__main__":
    assert frontier({"a":(1,4),"b":(5,2)},2)==(3.5,2,"a","b",.75)
    assert frontier({"a":(1,4)},3) is None
    assert interval({"a":(1,4),"b":(5,2)},3,3.5)==(.2,3/7)
    assert interval({"a":(1,4),"b":(5,2)},3,2)==(None,None)
    summarize(out,"frontier.csv",lock)
    if lock["version"]=="v161b":
        prior=Path("../transfer_reserve_v161")
        cfg=json.loads((prior/"lock.json").read_text())
        assert cfg["pairs"]==lock["pairs"]
        summarize(prior/"results","discovery.csv",cfg)
