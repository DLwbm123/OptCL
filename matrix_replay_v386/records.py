"""Pinned script configuration. Keep task-end and post-handoff accuracy separate."""
import sys
from pathlib import Path
import json
import math
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
archive=here.parent/"visual_benchmark_v170"
arms=("continuous","response","restart")


def load(path):
    return json.loads(path.read_text())


def validate():
    p=load(here/"plan.json")
    src=load(archive/"plan.json")
    assert __debug__ and src["frozen"] and p["version"]==386 and p["frozen"]
    assert p["source"]==src["source"]=="59a769f53c781c7ce5351551b1a4e948f6ca1619"
    assert p["gain"]==.05395185521001596 and p["lr"]==.002 and p["steps"]==7900
    assert p["rule_revision"]=="2b4ec603f886633fe5c784be6c91a7aaf0cb66a6"
    assert p["archive_rows"]==[2,52,54,56,58] and p["seeds"]==[1,2,3,4,5]
    assert p["derpp"]==dict(replay_batch_size=16,buffer_size=200,alpha=.25,beta=.25,temperature=2.)
    assert p["batch_size"]==128 and p["epochs"]==20 and p["clip"]==[2,6]
    assert p["memory_fraction"]==.1 and p["device"]==4
    assert p["max_seconds"]==21600 and p["cap_bytes"]==2_000_000_000
    assert p["jobs"]==[[s,arms[(s-1+k)%3]] for s in p["seeds"] for k in range(3)]
    for i,s in zip(p["archive_rows"],p["seeds"]):
        assert src["jobs"][i]==[1,3,0,s,0]
    return p


def cells(r,s,a):
    base=a=="fogo"
    assert r["job"]==[1,3,0,s,int(not base)]
    assert r["rule"]==("reference" if base else a)
    assert r["info"]==dict(train=[10000]*5,tests=[2000]*5,sequence=[[2*i,2*i+1] for i in range(5)])
    assert len(r["stages"])==5 and math.isfinite(r["elapsed"]) and r["elapsed"]>0
    g={}
    for j,z in enumerate(r["stages"]):
        assert z["stage"]==j+1 and z["steps"]==1580 and z["epochs"]==20
        assert len(z["all"])==j+1 and z["history"]>0 and z["peak"]>0 and z["secs"]>0
        assert z["rates"]==([.002,.0005,.0005] if base else [.002])
        if not base:
            start=0 if a=="restart" else j*1580
            assert z["start_step"]==start and z["end_step"]==start+1580
            assert z["tick"]==(z["end_step"] if a=="response" else None)
            assert z["low_rate"]==79 and z["main_rate"]==1501
            assert z["buffer"]==200 and z["seen"]==200000*(j+1) and z["replay_calls"]==j*1580
            assert z["buffer_bytes"]>0 and z["params"]>0 and z["objects"]>0
            assert z["updated"]==10 and 0<=z["gram"]<.001
            assert 0<z["backbone_grad"]<=2.001 and 0<z["head_grad"]<=6.001
        for t,x in enumerate(z["all"]):
            h=round(2000*x)
            assert 0<=h<=2000 and abs(h/2000-x)<1.e-7
            g[j,t]=h
    last=[g[4,t]/2000 for t in range(5)]
    m=r["metrics"]
    assert abs(mean(last)-m["cl/avg_acc"])<1.e-7 and abs(mean(last)-r["stages"][-1]["ap"])<1.e-7
    joint=m["final/acc_full"]
    assert 0<=joint<=1 and abs(joint-round(joint*10000)/10000)<1.e-7
    if not base:
        b=r["batching"]
        assert b["split_hits"]==[g[4,t] for t in range(5)]
        assert b["full_hits"]==b["pooled_before"]==round(10000*joint)
        assert 0<=b["changed_in_tail"]<=b["changed"]<=10000
        assert b["pooled_gained"]>=0 and b["split_lost"]>=0
        assert b["pooled_gained"]+b["split_lost"]<=b["changed"]
        assert b["full_hits"]-sum(b["split_hits"])==b["pooled_gained"]-b["split_lost"]
        assert all(math.isfinite(b[k]) and b[k]>=0 for k in
                   ("max_logit_delta","max_switched_margin","pooled_repeat_delta"))
        assert b["max_switched_margin"]<=2*b["max_logit_delta"]+1.e-6
    af=[]
    for t in range(4):
        assert abs(last[t]-m[f"final/acc_t{t}"])<1.e-7
        best=m[f"final/best_ever_t{t}"]
        assert max(g[j,t]/2000 for j in range(t,5))<=best+1.e-7 and best<=1
        af.append(best-last[t])
        assert abs(af[-1]-m[f"final/forgetting_t{t}"])<1.e-7
    # This upstream benchmark includes the current task in both AF and BWT.
    implied=5*m["cl/forgetting"]-sum(af)+last[4]
    assert last[4]-1.e-7<=implied<=1+1.e-7
    assert abs(round(2000*implied)/2000-implied)<1.e-7
    if not base:
        assert abs(r["last_best"]-implied)<1.e-7
    assert abs(m["cl/forgetting"]-r["stages"][-1]["af"])<1.e-7
    assert abs(mean(last)-mean(g[t,t]/2000 for t in range(5))-m["cl/bwt"])<1.e-7
    return g


def previous(p,s):
    j=p["archive_rows"][s-1]
    r=load(archive/f"results/run-{j}.json")
    cells(r,s,"fogo")
    return r


def prerequisite():
    p=validate()
    for s in p["seeds"]:
        previous(p,s)
    return {"seeds":p["seeds"]}


def verify(i,path,p=None):
    p=p or validate()
    s,a=p["jobs"][i]
    r=load(path)
    assert r["row"]==i and r["version"]==386 and r["gpu"]==p["device"]
    assert r["info"]==previous(p,s)["info"]
    cells(r,s,a)
    for j in range(i-i%3,i):
        other=load(out/f"run-{j}.json")
        u,v=r["stages"][0],other["stages"][0]
        assert u["params"]==v["params"] and u["objects"]==v["objects"]
        for k in ("backbone_grad","head_grad"):
            assert math.isclose(u[k],v[k],rel_tol=1.e-6,abs_tol=1.e-7)
        if "response" not in (a,other["rule"]):
            assert u["all"]==v["all"]
    return r
