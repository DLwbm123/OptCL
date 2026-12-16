"""Post hoc checks of the path correction and retention on the very next task."""
import csv
import math
from statistics import mean
from analyze import read,save,out,bench,modes,keys


def summarize(checks):
    def total(k):
        return math.fsum(q["inside"][k] for q in checks)
    count=total("count")
    left,right,cap,*_=[math.fsum(q["activity"][j] for q in checks) for j in range(5)]
    assert 0<=min(left,right,cap)<=max(left,right,cap)<=count+1e-4
    assert 0<total("before") and 0<total("norm2")
    assert total("correction2")<=.35**2*total("norm2")+1e-6
    return dict(touched=100*total("touched")/count,left=100*left/count,right=100*right/count,
                capped=100*cap/count,rms=100*math.sqrt(total("correction2")/total("norm2")),
                reduction=100*(1-total("applied")/total("before")),
                work_error_ppb=1e9*abs(total("final_work")-total("work"))/total("work"))


def response():
    lookup={}
    for v in csv.DictReader((out/"tasks.csv").open()):
        lookup[int(v["row"]),int(v["stage"]),int(v["task"])]=100*int(v["hits"])/int(v["total"])
    prev={int(v["pair"]):v for v in csv.DictReader((out/"retention-paired.csv").open()) if v["cohort"]=="old"}
    phases=[]
    runs=[]
    for src in csv.DictReader((out/"streams.csv").open()):
        if src["optimizer"]!="v169":
            continue
        i=int(src["row"])
        label={k:src[k] for k in ("bench","method","order","seed","pair","row")}
        assert i%2 and int(src["pair"])==(i-1)//2
        record=read(out/f"run-{i}.json")
        assert record["rule"]=="path"
        checks=[]
        shifts=[]
        for t,stage in enumerate(record["stages"][1:],2):
            q=stage["checks"]
            assert len(q["activity"])==5 and q["inside"]["count"]>0
            checks.append(q)
            # The same preceding task, first evaluated at acquisition, then again one task later.
            def change(row):
                return lookup[row,t,t-1]-lookup[row,t-1,t-1]
            a,b=change(i-1),change(i)
            shifts.append(b-a)
            phases.append(dict(**label,stage=t,reference_change=a,candidate_change=b,
                               change_gap=b-a,**summarize([q])))
        assert abs(mean(shifts)-float(prev[int(src["pair"])]["first_change"]))<1e-5
        runs.append(dict(**label,change_gap=mean(shifts),**summarize(checks)))
    assert len(prev)==len(runs)
    summary=[]
    for b,m in keys:
        part=[v for v in runs if v["bench"]==bench[b] and v["method"]==modes[m]]
        if part:
            metrics=("change_gap","touched","left","right","capped","rms","reduction")
            summary.append(dict(bench=bench[b],method=modes[m],n=len(part),
                                **{k:mean(r[k] for r in part) for k in metrics},
                                max_work_error_ppb=max(r["work_error_ppb"] for r in part)))
    save("response-phases",phases)
    save("response",summary)


if __name__=="__main__":
    response()
