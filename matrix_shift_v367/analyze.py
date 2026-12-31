"""Report overlap between endogenous scores and external evaluation markers."""
from pathlib import Path
import sys
from statistics import mean
import json
import math
from collections import defaultdict
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_shift_v367.study import validate

out=here/"results"
NAMES=("log","relative","input","output","angle")


def main():
    p=validate()
    previous=parent.validate()
    observed,cells=parent.get(p,resultdir=out)
    reference,prior=parent.get(previous)
    assert len(observed)==10
    points=[]
    background=defaultdict(list)
    switch=defaultdict(list)
    matches=[]
    for i,(m,o,s,arm) in enumerate(p["jobs"]):
        g=m if o else "mixed"
        row=json.loads((out/f"run-{i}.json").read_text())
        j=reference[g,o,s,"none"]["row"]
        original=json.loads((parent.out/f"run-{j}.json").read_text())
        def hits(rec):return [v["hits"] for v in rec["stages"]]
        same=hits(original)==hits(row)
        matches.append(dict(row=i,parent_row=j,same=same))
        cuts=[x["tick"] for x in row["stages"][:-1]] if o else []
        for ph in [0,2,4]:
            series=row["traces"][str(ph)]
            assert len(series)==(row["tick"]-ph)//5-4
            obs={}
            for b,vec in enumerate(series,5):
                t=ph+5*b
                assert len(vec)==5 and all(math.isfinite(z) and z>=0 for z in vec)
                obs[t]=dict(zip(NAMES,vec,strict=True))
                bg=all(not 0<t-cut<=20 for cut in cuts)
                for k,z in obs[t].items():
                    if bg:
                        background[g,ph,k].append(z)
            for cut in cuts:
                for k in NAMES:
                    early=[obs[t][k] for t in obs if 0<t-cut<=10]
                    assert len(early)==2
                    switch[g,ph,k].append(max(early))
                    points.append(dict(row=i,group=g,order=o,seed=s,phase=ph,
                                       cutoff=cut,metric=k,first=early[0],second=early[1]))
    parent.write(out/"replay_check.csv",matches)
    assert all(m["same"] for m in matches),matches
    parent.write(out/"switches.csv",points)
    summary=[]
    scores=[]
    for k in NAMES:
        rates={}
        for g in ("transformer","cnn","mixed"):
            for ph in (0,2,4,"all"):
                phases=[ph] if ph!="all" else [0,2,4]
                bg=[z for u in phases for z in background[g,u,k]]
                pos=[z for u in phases for z in switch[g,u,k]]
                bg_rate=mean(v>2 for v in bg)
                coverage=mean(v>2 for v in pos) if pos else None
                if ph=="all":
                    rates[g]=bg_rate,coverage
                summary.append(dict(metric=k,group=g,phase=ph,events=len(pos),
                                    reached=sum(v>2 for v in pos),event_rate=coverage,
                                    background=len(bg),active=sum(v>2 for v in bg),rate=bg_rate))
        c=min(rates[g][1] for g in ("cnn","transformer"))
        f=max(z[0] for z in rates.values())
        scores.append(dict(metric=k,coverage=c,background=f,eligible=c>=.6 and f<=.08,score=c-2*f))
    parent.write(out/"summary.csv",summary)
    parent.write(out/"ranking.csv",scores)
    winners=[z for z in scores if z["eligible"]]
    best=max(winners,key=lambda z:z["score"])["metric"] if winners else None
    result=dict(winner=best,exact=len(matches),ticks=sum(d["tick"] for d in observed.values()))
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,scores)


if __name__=="__main__":
    main()
