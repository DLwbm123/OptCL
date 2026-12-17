"""Compare stand-alone optimizers inside an unchanged external training method."""
import json
from pathlib import Path
from statistics import mean
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"matrix_population_work_v195"
spec=importlib.util.spec_from_file_location("source_audit",prev/"analyze.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from metrics import read,save,compare,score


def verify(s,rule):
    assert "readout" not in s and s["checks"]["gradient_only"]
    assert s["optimizer_history"]==4*sum(q["columns"]*q["matrices"] for q in s["profiles"])==128108
    assert all(0<q["norm"]<=s["stage"]**.5+1.e-4 for q in s["profiles"])
    base.verify(dict(s,optimizer_history=0),"zero")
    if s["stage"]>1:
        z=s["checks"]
        assert abs(z["scale"]-(36)**(-.5))<1.e-9
        for a in z["parts"]:
            assert 0<=a["coherence"]<=1 and 0<=a["target"]<=z["scale"]+1.e-6
            assert -1.e-5<=a["main"]<=1.00001 and a["after"]>=a["target"]-a["zero"]-1.e-4
            assert 0<=a["valid"]<=1 and 0<=a["contrast"]<=1.00001
            assert -1.e-6<=a["overlap"]<=1.00001 and a["history_mass"]<=s["stage"]-1+1.e-4
            if rule=="passive":
                assert a["target"]==0. and a["coherence"]==0.


def analyze():
    plan=read(here/"plan.json")
    reference=base.previous
    cfg=read(reference/"plan.json")
    assert plan["rules"]==["passive","active"]*2 and plan["epochs"]==50
    assert all(plan[k]==cfg[k] for k in ("partition","heldout","source","rate","target","ap_gain","tolerance"))
    data=[read(out/f"run-{i}.json") for i in range(4)]
    comparisons,choices,decisions,switch,parts=[],[],{},[],[]
    for d,method in enumerate(("passive","active")):
        pairs=[]
        for i in (0,2):
            g=read(reference/"results"/f"run-{i+4}.json")
            u=read(reference/"results"/f"run-{i+5}.json")
            x=data[i+d]
            assert x["rule"]==method and x["job"]==u["job"]==plan["jobs"][i+d]
            assert x["stages"][0]["all"]==u["stages"][0]["all"]
            assert x["info"]==g["info"]==u["info"]
            base.profile(x,switch,parts)
            now=score(x,plan,i+d,[],3,method,4,"development",lambda s:verify(s,method))
            old=score(u,cfg,i+5,[],3,"rms",4,"development")
            comparisons.append(dict(seed=now["seed"],method=method,**{k:now[k]-old[k] for k in
                            ("ap","af","old","learn","last","first")}))
            pairs.append(((i+4,g,4),(i+d,x,4)))
        decision=compare(here,3,pairs,"development",method+"-",method,lambda s:verify(s,method))
        ap=mean(100*mean(x["stages"][-1]["all"]) for _,(_,x,_) in pairs)
        decision["beats_uniform"]=all(z["ap"]>1.e-8 for z in comparisons if z["method"]==method)
        if decision["passed"] and decision["beats_uniform"] and ap>plan["min_ap"]+1.e-8:
            choices.append((ap,method=="active",method))
        decisions[method]=decision
    assert len(switch)==12 and len(parts)==792
    for name,rows in [("vs-uniform",comparisons),("switch",switch),("work",parts)]:
        save(out,name,rows)
    result=dict(decisions=decisions,selection=max(choices)[2] if choices else None)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["selection"])


if __name__=="__main__":
    analyze()
