"""Do not pool task-ID performance with unmasked class-incremental accuracy."""
from pathlib import Path
from statistics import mean
import json
import sys

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"hundred_development_v181"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save,compare,score


def verify(s):
    z=s["checks"]
    assert z["gradient_only"] and z["mean"]["uphill"]==0
    assert s["history_step"]==s["selected_step"]<=s["steps"]
    assert s["optimizer_history"]==s["proposed_size"]>0
    assert s["max_excess"]<.01
    assert s["carried"]==(z["blocks"]-int(s["private_restore"]) if s["stage"]>1 else 0)
    if s["stage"]>1:
        assert z["negative"]<.0001 and z["violation"]<.0001
        assert len(z["parts"])==z["blocks"]
        for v in z["parts"]:
            assert 0<=v["active"]<=1 and 0<=v["relative_length"]<1.001
            assert all(0<=v[k]<1.001 for k in ("left_fraction","right_fraction"))


def analyze():
    cfg=read(previous/"plan.json")
    plan=read(here/"plan.json")
    assert plan["rules"]==["full"]*4 and plan["replay_owner"]=={"2":None,"3":"trainer"}
    assert all(plan[k]==cfg[k] for k in ("partition","heldout","source","rate","target","ap_gain","tolerance"))
    data=[read(out/f"run-{i}.json") for i in range(4)]
    criteria,controls,parts={},[],[]
    for b,name in [(2,"task"),(3,"class")]:
        pairs=[]
        now=[]
        for j,x in enumerate(data):
            if x["job"][0]!=b:
                continue
            i,k=plan["baseline"][j],plan["uniform"][j]
            g=read(previous/"results"/f"run-{i}.json")
            u=read(previous/"results"/f"run-{k}.json")
            assert x["job"]==plan["jobs"][j]==u["job"] and x["rule"]=="full"
            assert x["info"]==g["info"]==u["info"]
            keys=["all","steps","selected_step","lr"]+(["masked","selected_epoch"] if b==2 else [])
            assert all(x["stages"][0][v]==u["stages"][0][v] for v in keys)
            a=score(x,plan,j,[],b,"full",4,"development",verify)
            y=score(u,cfg,k,[],b,"rms",4,"development")
            now.append(a)
            controls.append(dict(benchmark=name,seed=a["seed"],**{v:a[v]-y[v] for v in
                           ("ap","af","old","learn","last","first","steps")}))
            for s in x["stages"][1:]:
                for z,c in enumerate(s["checks"]["parts"]):
                    parts.append(dict(benchmark=name,seed=a["seed"],stage=s["stage"],matrix=z,**c))
            pairs.append(((i,g,4),(j,x,4)))
        assert len(pairs)==2
        t=compare(here,b,pairs,"development",name+"-","full",verify)
        t["beats_uniform"]=all(y["ap"]>1.e-8 for y in controls if y["benchmark"]==name)
        t["above_previous"]=b==2 or mean(x["ap"] for x in now)>plan["min_ap"]+1.e-8
        t["eligible"]=t["passed"] and t["beats_uniform"] and t["above_previous"]
        criteria[name]=t
    assert len(parts)==504
    save(out,"vs-uniform",controls)
    save(out,"work",parts)
    (out/"decision.json").write_text(json.dumps(criteria,indent=2)+"\n")


if __name__=="__main__":
    analyze()
