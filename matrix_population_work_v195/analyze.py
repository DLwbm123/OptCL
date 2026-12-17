"""Separate the effect of constraining shared batch motion from a change of step size."""
from pathlib import Path
from statistics import mean
import json
import sys

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"hundred_development_v181"
sys.path.insert(0,str(here.parent/"matrix_channel_response_v184"))
from switch import phases
from metrics import read,save,score,compare


def verify(stage,rule):
    assert stage["optimizer_history"]==0 and stage["checks"]["mean"]["uphill"]==0
    if stage["stage"]==1:
        assert "parts" not in stage["checks"]
        return
    z=stage["checks"]
    assert z["violation"]<1.e-4 and z["negative"]<1.e-4 and len(z["parts"])==22
    for part in z["parts"]:
        assert 0<=part["active"]<=1 and 0<=part["zero"]<=1
        assert part["common"]<=dict(half=.5,zero=0.)[rule]*part["work"]+1.e-5


def profile(x,table,details):
    tag=dict(seed=x["job"][3],method=x["rule"])
    full,within={},{}
    for stage in x["stages"]:
        t=stage["stage"]
        for i,(u,v) in enumerate(zip(stage["all"],stage["within"],strict=True),1):
            assert u<=v+1.e-7
            full[t,i]=100*u
            within[t,i]=100*v
        if t>1:
            for m,r in enumerate(stage["checks"]["parts"]):
                details.append(dict(**tag,stage=t,matrix=m,**r))
    for key,grid in [("all",full),("within",within),("cross",{k:within[k]-full[k] for k in full})]:
        table.append(dict(**tag,metric=key,**phases(grid),old=mean(grid[10,j] for j in range(1,10))))


def analyze():
    plan=read(here/"plan.json")
    cfg=read(previous/"plan.json")
    assert plan["rules"]==["half","zero"]*2 and plan["candidates"]==dict(half=.5,zero=0.)
    assert all(cfg[k]==plan[k] for k in ("rate","target","source","partition","heldout","tolerance","ap_gain"))
    current=[read(out/f"run-{i}.json") for i in range(4)]
    table,parts,others,choices=[],[],[],[]
    decisions={}
    for offset,rule in enumerate(["half","zero"]):
        pairs,rows=[],[]
        for i in [0,2]:
            a=read(previous/"results"/f"run-{4+i}.json")
            b=read(previous/"results"/f"run-{5+i}.json")
            x=current[i+offset]
            assert x["rule"]==rule and x["job"]==b["job"]==plan["jobs"][i+offset]
            assert x["info"]==a["info"]==b["info"] and x["stages"][0]["all"]==b["stages"][0]["all"]
            profile(x,table,parts)
            now=score(x,plan,i+offset,[],3,rule,4,"development",lambda s:verify(s,rule))
            before=score(b,cfg,i+5,[],3,"rms",4,"development")
            rows.append(now)
            others.append(dict(seed=now["seed"],method=rule,**{k:now[k]-before[k]
                                                       for k in ("ap","af","learn","last","old","first")}))
            pairs.append(((4+i,a,4),(i+offset,x,4)))
        decision=compare(here,3,pairs,"development",rule+"-",rule,lambda s:verify(s,rule))
        decision["above_uniform"]=all(x["ap"]>1.e-8 for x in others if x["method"]==rule)
        ap=mean(row["ap"] for row in rows)
        decision["above_previous"]=ap>plan["min_ap"]+1.e-8
        if decision["passed"] and decision["above_uniform"] and decision["above_previous"]:
            choices.append((ap,rule=="half",rule))
        decisions[rule]=decision
    parts_summary=[]
    for rule in ["half","zero"]:
        for j in range(22):
            rs=[r for r in parts if r["method"]==rule and r["matrix"]==j]
            assert len(rs)==18
            z={k:mean(r[k] for r in rs) for k in list(rs[0])[4:]}
            parts_summary.append(dict(method=rule,matrix=j,**z,
                  before_ratio=z["base_common"]/max(z["base_work"],1.e-20),
                  after_ratio=z["common"]/max(z["work"],1.e-20)))
    assert len(table)==12 and len(parts)==792
    for file,block in [("switch",table),("work",parts),("per-matrix",parts_summary),("vs-uniform",others)]:
        save(out,file,block)
    result=dict(decisions=decisions,selection=max(choices)[2] if choices else None)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["selection"])


if __name__=="__main__":
    analyze()
