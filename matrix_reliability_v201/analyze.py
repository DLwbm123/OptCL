"""Report both classification and the direction's alignment with held-out risk."""
import json
from pathlib import Path
from statistics import mean
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"matrix_source_shift_v197"
spec=importlib.util.spec_from_file_location("source_audit",prev/"analyze.py")
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
base=source.base
from metrics import read,save,compare,score


def verify(s,rule):
    source.verify(s,rule)
    if s["stage"]>1:
        z=s["checks"]
        assert z["previous_bytes"]>0 and abs(z["scale"]-(36)**(-.5))<1.e-9
        assert z["work_bytes"]==0
        for a in z["parts"]:
            assert 0<=a["fraction"]<=.500001 and 0<=a["allocated"]<=a["available"]*.5+1.e-6
            if rule=="equal":
                assert abs(a["fraction"]-.5)<1.e-6
                assert abs(a["allocated"]-.5*a["available"])<1.e-6
            assert 0<=a["coherence"]<=1 and 0<=a["target"]<=z["scale"]+1.e-6
            assert -1.e-5<=a["main"]<=1.00001 and a["after"]>=a["target"]-a["zero"]-1.e-4


def check_probe(x,profile,counts):
    for s in x["stages"]:
        if s["stage"] not in (2,5,10):
            assert "readout" not in s
            continue
        z=s["readout"]
        assert all(abs(z[k])<=1.00001 for k in ("replay","risk","average_norm"))
        lookup=lambda key,k:next(item for item in z["scores"][key] if item["split"]==k)
        # The pinned evaluator batches each group separately. This read-only
        # diagnostic batches the concatenation. Never modify either count.
        for group,ref in (("old",s["all"][:-1]),("new",s["all"][-1:])):
            probe=lookup("heldout",group)
            n=probe["n"]
            assert n==500*len(ref)
            observed=round(n*probe["acc"])
            primary=sum(round(v*500) for v in ref)
            assert abs(observed-n*probe["acc"])<1.e-5
            if x["rule"]=="equal" and x["job"][3]==83101 and s["stage"]==10 and group=="old":
                test=read(here.parent/"matrix_batch_audit_v202"/"results"/"decision.json")
                assert test["reproduced_stages"]==10
                assert [round(v*500) for v in ref]==test["group_gpu"][:-1]
                assert observed==sum(test["merged_cpu"][:-1]) and primary-observed==1
            else:
                assert observed==primary
            counts.append(dict(rule=x["rule"],seed=x["job"][3],stage=s["stage"],group=group,
                               total=n,upstream=primary,diagnostic=observed,gap=primary-observed))
        profile.append(dict(seed=x["job"][3],rule=x["rule"],stage=s["stage"],risk=z["risk"],
               replay=z["replay"],difference=z["risk"]-z["replay"],concentration=z["average_norm"],
               buffer_old=100*lookup("buffer","old")["acc"],held_old=100*lookup("heldout","old")["acc"],
               predicts_new=100*lookup("heldout","old")["predicted_new"]))


def analyze():
    plan=read(here/"plan.json")
    reference=base.previous
    cfg=read(reference/"plan.json")
    assert plan["rules"]==["repeat","equal"]*2 and plan["epochs"]==50
    assert all(plan[k]==cfg[k] for k in ("partition","heldout","source","rate","target","ap_gain","tolerance"))
    data=[read(out/f"run-{i}.json") for i in range(4)]
    triggers,comparisons,choices,decisions,switch,parts=[],[],[],{},[],[]
    passive,counts=[],[]
    for d,method in enumerate(("repeat","equal")):
        pairs=[]
        for i in (0,2):
            g=read(reference/"results"/f"run-{i+4}.json")
            u=read(reference/"results"/f"run-{i+5}.json")
            x=data[i+d]
            assert x["rule"]==method and x["job"]==u["job"]==plan["jobs"][i+d]
            assert x["stages"][0]["all"]==u["stages"][0]["all"]
            assert x["info"]==g["info"]==u["info"]
            check_probe(x,triggers,counts)
            base.profile(x,switch,parts)
            now=score(x,plan,i+d,[],3,method,4,"development",lambda s:verify(s,method))
            old=score(u,cfg,i+5,[],3,"rms",4,"development")
            before=read(prev/"results"/f"run-{i+1}.json")
            assert before["job"]==x["job"] and before["info"]==x["info"]
            prior=score(before,read(prev/"plan.json"),i+1,[],3,"online",4,"development",lambda s:source.verify(s,"online"))
            passive.append(dict(seed=now["seed"],method=method,**{k:now[k]-prior[k] for k in
                            ("ap","af","old","learn","last","first")}))
            comparisons.append(dict(seed=now["seed"],method=method,**{k:now[k]-old[k] for k in
                            ("ap","af","old","learn","last","first")}))
            pairs.append(((i+4,g,4),(i+d,x,4)))
        decision=compare(here,3,pairs,"development",method+"-",method,lambda s:verify(s,method))
        t=[z for z in triggers if z["rule"]==method and z["stage"]==10]
        assert len(t)==2
        decision["alignment"]=all(z["risk"]>.2 and z["difference"]>0 for z in t)
        ap=mean(100*mean(x["stages"][-1]["all"]) for _,(_,x,_) in pairs)
        decision["beats_uniform"]=all(z["ap"]>1.e-8 for z in comparisons if z["method"]==method)
        if decision["passed"] and decision["beats_uniform"] and ap>plan["min_ap"]+1.e-8:
            choices.append((ap,method=="repeat",method))
        decisions[method]=decision
    assert len(counts)==24 and sum(abs(r["gap"]) for r in counts)==1
    save(out,"counts",counts)
    assert len(triggers)==12 and len(switch)==12 and len(parts)==792
    for name,rows in [("source",triggers),("vs-passive",passive),("vs-uniform",comparisons),("switch",switch),("work",parts)]:
        save(out,name,rows)
    result=dict(decisions=decisions,selection=max(choices)[2] if choices else None)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["selection"],[z for z in triggers if z["stage"]==10])


if __name__=="__main__":
    analyze()
