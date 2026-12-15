"""Two measurement limits. The derivative ceiling uses squared gradient energy, not a sign."""
from pathlib import Path
from math import sqrt
from analyze import table,out
from diagnose import read,reduce


def budget(n):
    rows=[]
    for r in read("left",n):
        x={k:r[k] for k in ("model","arm","pair","stage")}
        for k in ("grad","move"):
            u,v=(float(r[s+"_"+k]) for s in ("right","left"))
            assert min(u,v)>=0 and u+v<100+1e-5
            for side,val in (("right",u),("left",v),("rest",max(0.,100-u-v))):
                x[side+"_"+k]=val
        for side in ("right","left","rest"):
            x[side+"_bound"]=sqrt(x[side+"_grad"]*x[side+"_move"])
        assert sum(x[z+"_bound"] for z in ("right","left","rest"))<=100+1e-5
        rows.append(x)
    table(out/f"limits-{n}.csv",rows)
    fields=list(rows[0])[4:]
    means=list(reduce(rows,["model","arm","stage"],fields))
    table(out/f"limits-means-{n}.csv",means)
    return means


def gap(n):
    data=[]
    for r in read("cohort-means",n):
        start,end,local=(float(r[k]) for k in ("entry","end","end_local"))
        assert local>=end
        data.append(dict(model=r["model"],arm=r["arm"],tasks=r["tasks"],
                         entry=start,joint=end,oracle=local,headroom=local-end,
                         minimum_deficit=max(0.,start-local)))
    table(out/f"group-limits-{n}.csv",data)


if __name__=="__main__":
    for p in out.glob("left-[0-9]*.csv"):
        budget(int(p.stem.split("-")[-1]))
    for p in out.glob("cohort-means-[0-9]*.csv"):
        gap(int(p.stem.split("-")[-1]))
