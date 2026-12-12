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
    for arm in ("tangent","open","mirror","ambient"):
        steps=[]
        probes=[]
        effects=[]
        records=[]
        used=[]
        for _,seed in cfg["pairs"]:
            obj=read(out/f"{seed}-{arm}.json")
            ref=read(out/f"{seed}-dual.json")
            assert all(row[0]==ref["matrices"][k][0] for k,row in obj["matrices"].items())
            for stage in obj["stages"]:
                checks=stage["checks"]
                assert len(checks)==15 and max(c["kkt"] for c in checks)<1.e-6
                last=checks[-1]
                used.append(last["stored"])
                if "memory" in last:
                    records.append(last["memory"])
                if "entry" not in last:
                    continue
                probes.append(last["entry"])
                steps.extend([c["steering"] for c in checks])
                z=last["steering"]
                effects.append([a-b for a,b in zip(z["after"],z["before"])])
        assert len(effects)==9*len(cfg["pairs"])==len(probes)
        assert len(steps)==15*len(effects)
        assert (len(records)==0 and max(used)==0) if arm=="open" else len(records)==len(probes)
        active=[c for c in steps if c["count"]]
        maximum=lambda key:max(c[key] for c in active)
        average=lambda key:mean(c[key] for c in active)
        stats[arm]=dict(calls=len(steps),active=len(active),blocks=sum(r["count"] for r in steps),
            norm=maximum("norm"),leak=maximum("leak"),rounding=maximum("rounding"),
            formula=None if arm=="mirror" else maximum("identity"),
            slack=min(c["slack"] for c in active),positive=sum(c["predicted"]>0 for c in active),
            predicted=average("predicted"),baseline=average("baseline"),change=average("change"),
            min_cosine=min(c["cosine"] for c in active),max_bytes=max(used),
            mismatch=max(c["vjp_mismatch"] for c in probes+records),
            affine=max(max(c["orthogonality"],c["identity"]) for c in probes+records),
            retained=mean(c["retention"] for c in probes),
            worst=mean(min(u,v) for u,v in effects),
            gains=[mean(z) for z in zip(*effects)],
            wins=[sum(x>0 for x in z) for z in zip(*effects)],differences=effects)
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
        paired["matched "+head]=diff("tangent/"+head,"dual/"+head)
    def value(name,key,i=0):
        return paired[name][key]["mean_ci"][i]
    v=lambda key:value("dual/linear",key)
    accuracy=v("acc")>=.5 and v("aaa")>0 and min(v("last"),v("plasticity"))>=-1.
    learning=v("last")>=2 and v("plasticity")>=.5 and min(v("acc"),v("aaa"))>=-.3
    test=all(value("adam/raw",k)>0 for k in ("acc","aaa")) and value("adam/raw","old")>=2.
    plastic=all(value("adam/raw",k)>=-1. for k in ("last","plasticity"))
    frozen=value("frozen/linear","acc")>=2 and value("frozen/linear","aaa")>0
    fixed=all(value(n+"/linear",k)>0 for n in ("profile","offline") for k in ("acc","aaa"))
    mechanism={k:all(value(k+"/linear",key)>0 for key in ("acc","aaa"))
               for k in ("mirror","ambient","open")}
    r=stats["tangent"]
    certified=max(r["norm"],r["leak"],r["formula"],r["affine"])<1.e-6 and r["slack"]>=-1.e-6
    certified=certified and r["rounding"]<.001 and r["predicted"]>0
    functional=[v>0 and n>len(r["differences"])/2 for v,n in zip(r["gains"],r["wins"])]
    qualify=certified and (accuracy or learning) and test and frozen and plastic
    if cfg.get("confirm"):
        qualify=qualify and value("frozen/linear","acc",1)>0 and (
            (cfg["accuracy"] and accuracy and value("dual/linear","acc",1)>0) or
            (cfg["learning"] and learning and value("dual/linear","last",1)>0))
    data=dict(accuracy=accuracy,learning=learning,certified=certified,functional=functional,
              frozen=frozen,retention=test,plasticity=plastic,qualifies=qualify,fixed=fixed,mechanism=mechanism)
    for name,info in (("decision",data),("paired",paired),("geometry",stats)):
        (out/(name+".json")).write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(data)
    print({k:v for k,v in r.items() if k!="differences"})


if __name__=="__main__":
    evaluate(Path(__file__).resolve().parent)
