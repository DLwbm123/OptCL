"""Separate the per-layer identity, the whole-network consequence and actual classification."""
from pathlib import Path
from statistics import mean
import sys
import json
import math
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
from cifar100_geometry_v94.analyze import read,readall,keys,interval


def scan(out,cfg):
    stats={}
    for arm in ("fidelity","open","shuffle"):
        raw=[]
        aligned=[]
        active=[]
        saved=[]
        for _,seed in cfg["pairs"]:
            obj=read(out/f"{seed}-{arm}.json")
            ref=read(out/f"{seed}-dual.json")
            assert all(row[0]==ref["matrices"][k][0] for k,row in obj["matrices"].items())
            for stage in obj["stages"][1:]:
                checks=stage["checks"]
                assert len(checks)==15 and max(c["kkt"] for c in checks)<1.e-6
                last=checks[-1]
                saved.append(last["history_bytes"])
                if last["s"]>0:
                    active.append(last["deployed"])
                for v in checks:
                    r=v["reallocation"]
                    raw.append(r)
                    if "actual_loss" in r:
                        aligned.append((r["scalar_loss"]-r["actual_loss"])/max(r["entry_loss"],1.e-20))
        assert len(aligned)==9*len(cfg["pairs"]) and len(raw)==len(aligned)*15
        def summary(items):
            valid=[s for s in items if s["count"]]
            agg=lambda k:sum(s[k] for s in valid)
            total=agg("radius_sq")
            return dict(calls=len(items),nontrivial=len(valid),layers=agg("count"),
                        error_ratio=agg("final")/agg("initial"),
                        identity_error=agg("gap")/agg("initial"),
                        prior_error=math.sqrt(agg("old")/total),
                        relative_move=math.sqrt(agg("step_sq")/total),
                        action_after_fp32=math.sqrt(agg("action_sq")/total),
                        norm_ratio=math.sqrt(agg("motion_sq")/total),
                        stored_ratio=math.sqrt(agg("applied_sq")/total))
        stats[arm]=dict(commit=summary(raw),live=summary(active),
                        wins=sum(x>0 for x in aligned),net_mean=mean(aligned),
                        individual=aligned,history_bytes=max(saved))
    return stats


def evaluate(folder):
    cfg=read(folder/"lock.json")
    out=folder/"results"
    m,_=readall(folder,cfg)
    stats=scan(out,cfg)
    a=cfg["primary"]+"/"+cfg["head"]
    def diff(x,y):
        cols={k:[u[k]-v[k] for u,v in zip(m[x],m[y])] for k in keys}
        return {k:dict(mean_ci=interval(v),positive=sum(x>0 for x in v),delta=v) for k,v in cols.items()}
    paired={k:diff(a,k) for k in m if k!=a}
    paired.update({k+" change of readout":diff(k+"/linear",k+"/within") for k in cfg["arms"]})
    for head in ("raw","within"):
        paired["matched "+head]=diff("fidelity/"+head,"dual/"+head)
    def value(name,key,i=0):
        return paired[name][key]["mean_ci"][i]
    v=lambda key:value("dual/linear",key)
    accuracy=v("acc")>=.5 and v("aaa")>0 and min(v("last"),v("plasticity"))>=-1.
    learning=v("last")>=2 and v("plasticity")>=.5 and min(v("acc"),v("aaa"))>=-.3
    test=all(value("adam/raw",k)>0 for k in ("acc","aaa")) and value("adam/raw","old")>=2.
    plastic=all(value("adam/raw",k)>=-1. for k in ("last","plasticity"))
    frozen=value("frozen/linear","acc")>=2 and value("frozen/linear","aaa")>0
    fixed=all(value(n+"/linear",k)>0 for n in ("profile","offline") for k in ("acc","aaa"))
    labels=all(value(n+"/linear",k)>0 for n in ("open","shuffle") for k in ("acc","aaa"))
    r=stats["fidelity"]
    certified=all(s["identity_error"]<1.e-6 and s["norm_ratio"]<=1.+1.e-7 and
                  s["action_after_fp32"]<.001 for s in (r["commit"],r["live"]))
    functional=r["wins"]>len(r["individual"])/2 and r["net_mean"]>0.
    qualify=certified and (accuracy or learning) and test and frozen and plastic
    if cfg.get("confirm"):
        qualify=qualify and value("frozen/linear","acc",1)>0 and (
            (cfg["accuracy"] and accuracy and value("dual/linear","acc",1)>0) or
            (cfg["learning"] and learning and value("dual/linear","last",1)>0))
    data=dict(accuracy=accuracy,learning=learning,certified=certified,functional=functional,
              frozen=frozen,retention=test,plasticity=plastic,qualifies=qualify,fixed=fixed,labels=labels)
    for name,info in (("decision",data),("paired",paired),("geometry",stats)):
        (out/(name+".json")).write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(data)
    print(r["commit"],r["live"],r["wins"],r["net_mean"])


if __name__=="__main__":
    evaluate(Path(__file__).resolve().parent)
