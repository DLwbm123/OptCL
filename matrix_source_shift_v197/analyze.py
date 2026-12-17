"""Report both classification and the direction's alignment with held-out risk."""
import json
from pathlib import Path
from statistics import mean
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"matrix_population_work_v195"
spec=importlib.util.spec_from_file_location("work_audit",prev/"analyze.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from metrics import read,save,compare,score

schema=read(here.parent/"matrix_channel_path_v186"/"checks.json")
size=4*sum(schema["dimensions"][i]*(9 if i not in (7,12,17,20,21) else 1) for i in range(22))


def verify(s,rule):
    assert s["optimizer_history"]==(size if rule=="stored" and s["stage"]<10 else 0)
    base.verify(dict(s,optimizer_history=0),"zero")


def check_probe(x,profile):
    for s in x["stages"]:
        if s["stage"] not in (2,5,10):
            assert "readout" not in s
            continue
        z=s["readout"]
        assert all(abs(z[k])<=1.00001 for k in ("replay","risk","average_norm"))
        lookup=lambda key,k:next(item for item in z["scores"][key] if item["split"]==k)
        assert abs(lookup("heldout","old")["acc"]-mean(s["all"][:-1]))<1e-5
        assert abs(lookup("heldout","new")["acc"]-s["all"][-1])<1e-5
        profile.append(dict(seed=x["job"][3],rule=x["rule"],stage=s["stage"],risk=z["risk"],
               replay=z["replay"],difference=z["risk"]-z["replay"],concentration=z["average_norm"],
               buffer_old=100*lookup("buffer","old")["acc"],held_old=100*lookup("heldout","old")["acc"],
               predicts_new=100*lookup("heldout","old")["predicted_new"]))


def analyze():
    plan=read(here/"plan.json")
    reference=base.previous
    cfg=read(reference/"plan.json")
    assert plan["rules"]==["stored","online"]*2 and plan["epochs"]==50
    assert all(plan[k]==cfg[k] for k in ("partition","heldout","source","rate","target","ap_gain","tolerance"))
    data=[read(out/f"run-{i}.json") for i in range(4)]
    triggers,comparisons,choices,decisions,switch,parts=[],[],[],{},[],[]
    for d,method in enumerate(("stored","online")):
        pairs=[]
        for i in (0,2):
            g=read(reference/"results"/f"run-{i+4}.json")
            u=read(reference/"results"/f"run-{i+5}.json")
            x=data[i+d]
            assert x["rule"]==method and x["job"]==u["job"]==plan["jobs"][i+d]
            assert x["stages"][0]["all"]==u["stages"][0]["all"]
            assert x["info"]==g["info"]==u["info"]
            check_probe(x,triggers)
            base.profile(x,switch,parts)
            now=score(x,plan,i+d,[],3,method,4,"development",lambda s:verify(s,method))
            old=score(u,cfg,i+5,[],3,"rms",4,"development")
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
            choices.append((ap,method=="stored",method))
        decisions[method]=decision
    assert len(triggers)==12 and len(switch)==12 and len(parts)==792
    for name,rows in [("source",triggers),("vs-uniform",comparisons),("switch",switch),("work",parts)]:
        save(out,name,rows)
    result=dict(decisions=decisions,selection=max(choices)[2] if choices else None)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["selection"],[z for z in triggers if z["stage"]==10])


if __name__=="__main__":
    analyze()
