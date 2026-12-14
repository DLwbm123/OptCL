"""Prospective three-step confirmation. Never pool the discovery with the new orders."""
import csv
import json
import math
import runpy
from pathlib import Path
from statistics import mean,stdev

here=Path(__file__).resolve().parent
engine=runpy.run_path(str(here.parent/"transfer_competition_v160"/"analyze.py"))
cfg=engine["cfg"]
read=engine["read"]
save=engine["save"]
out=engine["out"]
eps=cfg["gate"]["eps"]
models=cfg["settings"]
orders=engine["orders"]
groups=dict(vision=models[:2],all=models,**{m:[m] for m in models})


def table(name,folder=here):
    with (folder/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def audit():
    assert here==Path.cwd() and cfg["gate"]["primary"]=="plain"
    seen=read(here.parent/cfg["match"]/"lock.json")["pairs"]
    for col in (0,1):
        assert not set(p[col] for p in seen).intersection(p[col] for p in cfg["pairs"])
    refs=list((here/"references"/"results").glob("pair-*.json"))
    assert len(refs)==24
    for f in refs:
        r=read(f)
        assert r["job"]==2*r["i"] and r["arm"]=="fogo" and min(r["book_bytes"])>0
        assert r["steps"]==[540,495] and r["rates"]==[[.00005,.00005,.000005]]*2
        assert (r["fit"],r["held"])==(4200,300) and r["kind"] in models[:2]
    steps=[]
    slopes=[]
    for i in range(1,3*len(orders)+1):
        tag=engine["identity"](i)
        ac=read(out/f"pair-{i:02d}.json")["actions"]
        branches=ac["steps"]
        path=branches["plain"]["history"]
        for name,s in branches.items():
            history=s["history"]
            limit={"two":2,"bridge":1}.get(name,3)
            assert 0<len(history)<=limit
            if name in ("bridge","two","fixed"):
                n=min(len(path),2 if name=="two" else 1)
                assert len(history)>=n
                for a,b in zip(path[:n],history[:n]):
                    assert a["proof"]==b["proof"] and a["trials"]==b["trials"]
            tot=previous=0.
            for j,record in enumerate(history,1):
                meta=record["block"]
                p=record["proof"]
                assert meta["fresh_gain"]>=0 and meta["fresh_gap"]>=-1.e-8
                assert meta["fixed_step"]==(name=="fixed" and j>1)
                if not meta["fixed_step"]:
                    assert meta["applied_minimum"]>=-1.e-8
                assert -1.-eps<=meta["initial_cosine"]<=1.+eps
                trials=record["trials"]
                angles=[a for a in cfg["angles"] if tot+a<=cfg["cap_degrees"]]
                assert [v["degrees"] for v in trials]==angles[:len(trials)]
                accepted=[v for v in trials if v["accepted"]]
                assert len(accepted)<=1
                for v in trials:
                    assert v["orth"]<2.e-10 and v["norm_error"]<1.e-5
                    ok=(v["correct"]>=ac["start"]["correct"]-cfg["allow_miss"] and
                        v["ce"]<=ac["start"]["ce"]+cfg["delta_ce"] and
                        (name=="teacher" or v["change"]["pressure"]<=previous))
                    assert ok==v["accepted"]
                if accepted:
                    t=accepted[0]
                    assert trials[-1]==t
                    tot+=t["degrees"]
                    previous=t["change"]["pressure"]
                else:
                    assert j==len(history) and (p["lower"]<=0 or len(trials)==len(angles))
                steps.append(dict(**tag,arm=name,step=j,tried=len(trials),accepted=int(bool(accepted)),
                    degrees=tot,proxy=previous,relative=accepted[0]["relative"] if accepted else None,
                    cosine=meta["initial_cosine"],sequential=meta["sequential_cosine"],
                    original_min=meta["first_minimum"],applied_min=meta["applied_minimum"],
                    lower=meta["fresh_gain"],gap=meta["fresh_gap"],
                    norm_error=max([v["norm_error"] for v in trials]+[0.]),
                    orth=max([v["orth"] for v in trials]+[0.])))
                for term in cfg["goals"][name]:
                    slopes.append(dict(**tag,arm=name,step=j,objective=term,
                        first=meta["first_slopes"][term],applied=meta["applied_slopes"][term]))
            assert tot==s["degrees"] and tot<=cfg["cap_degrees"]
    save("steps",steps)
    save("slopes",slopes)
    return steps


def summarize_steps(steps):
    records=[]
    for group,kinds in groups.items():
        for name in cfg["goals"]:
            runs=[r for r in table("actions") if r["arm"]==name and r["kind"] in kinds]
            s=[r for r in steps if r["arm"]==name and r["kind"] in kinds]
            late=[r for r in s if r["step"]>1]
            counts=[sum(r["accepted"] for r in s if r["i"]==int(x["i"])) for x in runs]
            row=dict(group=group,arm=name,n=len(runs),moves=mean(counts),fallback=counts.count(0),
                multi=sum(k>=2 for k in counts),third=counts.count(3),later_attempts=len(late),
                fresh_cosine=mean(r["cosine"] for r in late) if late else None,
                first_reversal=sum(r["original_min"]< -eps for r in late),
                applied_reversal=sum(r["applied_min"]< -eps for r in late),
                proxy_failure=sum(float(r["old_proxy"])<0 and float(r["old_pressure"])>0 for r in runs))
            for metric in ("degrees","relative","a_delta","check","old","new","avg","old_blocked","new_blocked"):
                row[metric]=mean(float(r[metric]) for r in runs)
            records.append(row)
    save("behavior",records)


def effects():
    # The shared paired summaries are the single source for all endpoints.
    rows=table("by_order")
    focus=("old","new","avg","forget","old_within","old_blocked","new_within","new_blocked")
    draws=engine["draws"]
    results=[]
    for group,kinds in groups.items():
        for ref in ("base","joint_net","fogo",*cfg["gate"]["controls"]):
            if ref=="fogo" and "language" in kinds:
                continue
            part=[r for r in rows if r["group"]==group and r["arm"]=="plain" and r["reference"]==ref]
            assert [int(r["order"]) for r in part]==orders
            both=sum(float(r["old"])>eps and float(r["new"])>eps for r in part)
            for key in focus:
                v=[float(r[key]) for r in part]
                a=sum(x>eps for x in v)
                b=sum(x< -eps for x in v)
                ci=[None,None]
                if group=="vision" or (ref in ("base","joint_net","fogo","bridge") and key in focus[:4]):
                    boot=sorted(sum(v[j] for j in ids)/len(v) for ids in draws)
                    ci=[boot[math.ceil(q*len(boot))-1] for q in (.025,.975)]
                results.append(dict(group=group,arm="plain",reference=ref,metric=key,delta=mean(v),sd=stdev(v),
                    above=a,tied=len(v)-a-b,below=b,both_above=both,lo=ci[0],hi=ci[1]))
    save("effects",results)
    combined=[]
    for stage,d in (("discovery",here.parent/cfg["match"]),("replication",here)):
        for r in table("summary",d):
            if r["arm"] in ("base","joint_net","bridge","stable","plain","fogo"):
                combined.append(dict(stage=stage,**r))
    save("stages",combined)


if __name__=="__main__":
    steps=audit()
    engine["decision"](engine["summarize"](engine["collect"]()))
    summarize_steps(steps)
    effects()
