"""Score a single predeclared joint statistic. No selection among thresholds."""
from pathlib import Path
from statistics import mean
import sys
import json
import math
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365.analyze import write
from matrix_concurrence_v368.study import validate,counts,units

out=here/"results"


def main():
    p=validate()
    jobs=p["jobs"]
    periods=[]
    switch=[]
    for i,job in enumerate(jobs):
        model,o,seed,_=job
        d=json.loads((out/f"run-{i}.json").read_text())
        assert d["job"]==job and d["row"]==i and d["version"]==368
        assert d["split"]=="decision" and d["tick"]==(780 if o>=0 else 750)
        seq=p["orders"][o if o>=0 else 2]
        assert d["sequence"]==seq and len(d["stages"])==4
        for k,x in enumerate(d["stages"]):
            assert x["total"]==[counts[z] for z in (seq[:k+1] if o>=0 else seq)]
            assert x["tick"]==(15*sum(units[z] for z in seq[:k+1]) if o>=0 else [50,250,500,750][k])
            assert all(0<=n<=a for n,a in zip(x["hits"],x["total"],strict=True))
        cuts=[x["tick"] for x in d["stages"][:-1]] if o>=0 else []
        for ph in (0,2,4):
            values=d["traces"][str(ph)]
            assert len(values)==(d["tick"]-ph)//5-4
            t={b*5+ph:z for b,z in enumerate(values,5)}
            assert all(math.isfinite(z) and z>=0 for z in values)
            bg=[z for k,z in t.items() if not any(0<k-cut<=20 for cut in cuts)]
            tag=dict(row=i,model=model,order=o,seed=seed,phase=ph)
            ns=0
            for cut in cuts:
                e=[z for k,z in t.items() if 0<k-cut<=10]
                assert len(e)==2
                ns+=int(max(e)>2)
                switch.append(dict(**tag,cut=cut,first=e[0],second=e[1],covered=int(max(e)>2)))
            periods.append(dict(**tag,events=len(cuts),reached=ns,background=len(bg),active=sum(z>2 for z in bg)))
    assert len(switch)==3*3*4*3*2
    summary=[]
    for m in ("transformer","cnn"):
        for o in ("sequential","mixed",0,1,2,3):
            for ph in ("all",0,2,4):
                sample=[r for r in periods if r["model"]==m and (ph=="all" or r["phase"]==ph)
                      and (r["order"]==o or (o=="sequential" and r["order"]>=0) or (o=="mixed" and r["order"]==-1))]
                totals={k:sum(r[k] for r in sample) for k in ("events","reached","background","active")}
                summary.append(dict(model=m,order=o,phase=ph,**totals,
                      coverage=totals["reached"]/totals["events"] if totals["events"] else None,
                      rate=totals["active"]/totals["background"]))
    overall=[r for r in summary if r["phase"]=="all" and r["order"] in ("sequential","mixed")]
    assert len(overall)==4
    decision=dict(min_coverage=min(r["coverage"] for r in overall if r["events"]),
                  max_background=max(r["rate"] for r in overall))
    decision["eligible"]=decision["min_coverage"]>=.60 and decision["max_background"]<=.08
    write(out/"summary.csv",summary)
    write(out/"periods.csv",periods)
    write(out/"switches.csv",switch)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)
    for s in overall:
        print(s)


if __name__=="__main__":
    main()
