"""Read the diagnostics only after both streams finish. No candidate selection."""
from pathlib import Path
import json
from statistics import mean
import sys

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"hundred_development_v181"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import save,read


def analyze():
    plan=read(here/"plan.json")
    assert plan["audit"]==[2,5,10] and plan["rows"]==[5,7]
    raw=[read(out/f"run-{i}.json") for i in range(2)]
    curves,scores,align,prefixes,gaps=[],[],[],[],[]
    for i,x in enumerate(raw):
        base=read(prev/"results"/f"run-{plan['rows'][i]}.json")
        assert x["job"]==base["job"]==plan["jobs"][i] and x["info"]==base["info"]
        assert x["rule"]==base["rule"]=="rms" and base["gpu"]==x["gpu"]==4
        assert len(x["stages"])==10
        for t,(s,b) in enumerate(zip(x["stages"],base["stages"],strict=True),1):
            assert all(s[k]==b[k] for k in ("steps","epochs","lr","all"))
            tag=dict(stage=t,seed=x["job"][3])
            parts=s["curve"]
            assert len(set(q["epoch"] for q in parts))==len(parts)
            endpoint=mean(s["all"])*100
            last=s["all"][-1]*100
            available=[]
            for q in parts:
                assert len(q["all"])==t and 1<=q["epoch"]<=50
                row=dict(**tag,epoch=q["epoch"],train=100*q["train"],loss=q["loss"],
                         norm=q["gradient"],old=mean(q["all"][:-1])*100 if t>1 else "",
                         new=q["all"][-1]*100,ap=100*mean(q["all"]))
                if row["new"]>=last-plan["tolerance"]-1e-7:
                    available.append(row["ap"])
                curves.append(row)
            prefixes.append(dict(**tag,logged=len(parts),eligible=len(available),
                           ap=endpoint,last=last,upper=max(available+[endpoint])-endpoint))
            if t not in plan["audit"]:
                assert "readout" not in s
                continue
            assert len(s["readout"]["alignment"])==12
            records=s["readout"]["scores"]
            assert len(records)==8
            by={(q["source"],q["batch"],q["split"]):q for q in records}
            assert abs(by["heldout",False,"new"]["acc"]*100-last)<.0001
            assert abs(by["heldout",False,"old"]["acc"]-mean(s["all"][:-1]))<1.e-5
            for mode in (False,True):
                assert sum(by["buffer",mode,a]["n"] for a in ("old","new"))==500
                assert sum(by["heldout",mode,a]["n"] for a in ("old","new"))==500*t
            for k in ("old","new"):
                acc=lambda name,batch:100*by[name,batch,k]["acc"]
                a,b,c,d=acc("buffer",False),acc("heldout",False),acc("buffer",True),acc("heldout",True)
                gaps.append(dict(**tag,group=k,replay=a,held=b,gap=a-b,
                                 replay_mixed=c,held_mixed=d,gap_mixed=c-d,held_change=d-b))
            for q in records:
                scores.append(dict(**tag,**q))
            for q in s["readout"]["alignment"]:
                assert -1.000001<=q["cosine"]<=1.000001
                align.append(dict(**tag,**q))
    assert len(gaps)==12 and len(prefixes)==20
    for name,rows in [("curves",curves),("prefix",prefixes),("readouts",scores),("gradients",align),("gaps",gaps)]:
        if rows:
            save(out,name,rows)
    end=lambda rows:[q for q in rows if q["stage"]==10]
    old=[z for z in end(gaps) if z["group"]=="old"]
    new=[z for z in end(gaps) if z["group"]=="new"]
    cos=[z for z in end(align) if z["source"]=="replay" and z["component"]=="full" and not z["batch"]]
    assert len(old)==len(new)==len(cos)==2
    decision=dict(selection=None,matched=True,buffer_gap=all(z["gap"]>=20-1.e-8 for z in old),
                  batch_shift=all(z["held_change"]>=5.-1.e-8 for z in old)
                      and all(z["held_change"]>=-2.5-1.e-8 for z in new),
                  short_window=all(q["upper"]>=2-1.e-8 for q in end(prefixes)) if
                                    all(q["logged"]>1 for q in end(prefixes)) else None,
                  weak_replay_alignment=all(q["cosine"]<=.2+1.e-8 for q in cos))
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)
    print(end(gaps))
    print(end(prefixes))
    print(cos)


if __name__=="__main__":
    analyze()
