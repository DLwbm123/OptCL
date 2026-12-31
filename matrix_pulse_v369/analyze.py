"""Recompute performance and gain diagnostics. Comparators never see another trajectory."""
import json
import math
from pathlib import Path
from statistics import mean
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_validation_v365.explain import decompose
from matrix_pulse_v369.study import validate

out=here/"results"
arms=("pulse","pulse_reset","flat","late")


def calibration():
    source=here.parent/"matrix_concurrence_v368"/"results"
    assert json.loads((source/"decision.json").read_text())["eligible"]
    samples=[]
    for f in sorted(source.glob("run-*.json")):
        gain=0.
        a=[]
        for block,z in enumerate(json.loads(f.read_text())["traces"]["0"],5):
            gain=max(.75*gain,1.-2./max(z,1e-12))
            if block>=9:
                a.append(gain)
        samples.append(mean(a))
    assert len(samples)==30
    return mean(samples)


def getall(partial=False):
    p=validate()
    assert p["constant"]==calibration()
    origin=parent.validate()
    assert p["seeds"]==origin["seeds"]
    prev,c0=parent.get(origin)
    new,c1=parent.get(p,partial=partial,resultdir=out)
    for rows,cells,version in ((prev,c0,365),(new,c1,369)):
        for r in rows.values():
            r["source"]=version
        for c in cells:
            c["source"]=version
    assert not set(prev)&set(new)
    return {**prev,**new},c0+c1


def measures(p):
    stats=[]
    for i,(model,o,s,a) in enumerate(p["jobs"]):
        d=json.loads((out/f"run-{i}.json").read_text())
        raw=d["diagnostics"]
        assert raw["blocks"]==len(raw["score"])==(d["tick"]-40)//5
        assert all(0<=t<=1 for t in raw["used"])
        assert max(abs(e-max(0.,1.-2./max(z,1.e-12))) for z,e in
                   zip(raw["score"],raw["raw"],strict=True))<1e-5
        if a=="flat":
            assert max(abs(t-p["constant"]) for t in raw["used"])<1e-5
        if a=="late":
            assert not any(raw["used"][:4])
        cuts=[z["tick"] for z in d["stages"][:-1]] if o else []
        series={5*b:z for b,z in enumerate(raw["used"],9)}
        early=[v for t,v in series.items() if any(0<t-cut<=20 for cut in cuts)]
        rest=[v for t,v in series.items() if not any(0<t-cut<=20 for cut in cuts)]
        assert len(early)==(12 if o else 0)
        stats.append(dict(row=i,group=model if o else "mixed",seed=s,order=o,arm=a,
                          gain=mean(series.values()),initial=mean(early) if early else None,
                          other=mean(rest),active=mean(z>0 for z in raw["raw"])))
    parent.write(out/"gains.csv",stats)


def decide(diffs):
    refs={(r["group"],r["control"],r["metric"]):r for r in diffs
          if r["candidate"]=="pulse" and r["order"] in ("both",0)}
    def delta(g,b,m="ap"):
        return refs[g,b,m]["delta"]
    def test(b):
        return all(delta(g,b)>0 for g in ("cnn","transformer")) and max(
                  refs[g,b,"ap"]["positive"] for g in ("cnn","transformer"))>=4
    flags={g:(delta(g,"none")>0 and delta(g,"none","old")>0 and delta(g,"none","last")>=-1)
           for g in ("cnn","transformer")}
    flags["mixed"]=delta("mixed","none")>=-.5
    flags["performance"]=all(flags.values())
    flags["timing"]=test("late") and test("flat")
    flags["reference"]=test("pulse_reset")
    flags["advance"]=flags["performance"] and flags["timing"]
    return flags


def main():
    p=validate()
    rows,cells=getall()
    assert len(rows)==220 and len(cells)==2440
    pairs=[(a,b) for a in arms for b in ("none","window","adam")]
    pairs+=[("pulse",b) for b in arms[1:]]
    seeds,diffs=parent.compare(rows,p["seeds"],{g:pairs for g in ("transformer","cnn","mixed")})
    for filename,data in [("runs",list(rows.values())),("counts",cells),("summary",parent.summaries(rows)),
                          ("seed_differences",seeds),("contrasts",diffs)]:
        parent.write(out/(filename+".csv"),data)
    measures(p)
    decompose(here,"pulse")
    result=decide(diffs)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
