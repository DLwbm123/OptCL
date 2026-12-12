"""Separate optimization, head completion and the common classifier."""
from pathlib import Path
import sys
import json
import csv
import math
from statistics import mean,stdev
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
from cifar100_geometry_v94.analyze import read,readall,keys,interval,recalculate


def inspect(out,cfg,m):
    report={}
    with open(out/"auxiliary.csv","w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["order","seed","arm","head",*keys])
        for name in ("anchored","bare","silent","fixed","dual"):
            rows=[]
            end=[]
            for order,seed in cfg["pairs"]:
                obj=read(out/f"{seed}-{name}.json")
                stages=obj["stages"]
                for k,mat in obj["auxiliary"].items():
                    rec=recalculate(mat)
                    m.setdefault(name+"/"+k,[]).append(rec)
                    w.writerow([order,seed,name,k,*[rec[j] for j in keys]])
                target=obj["auxiliary"]["shadow"] if name=="dual" else obj["matrices"]["raw"]
                assert all(v["within"]==u["within"] for a,b in zip(obj["auxiliary"]["centered"],target)
                           for v,u in zip(a,b))
                for stage in stages:
                    calls=stage["checks"]
                    assert len(calls)==15
                    if name!="fixed":
                        assert max(r["kkt"] for r in calls)<1.e-6
                    rows.extend(r["rows"] for r in calls if "rows" in r)
                    end.append(calls[-1])
            assert len(rows)==len(end)*(1 if name=="dual" else 15)
            exposed=[x["live"] for x in end]
            exits=[x["rows"] for x in end]+exposed
            check=rows+exposed
            last=exposed[9::10]
            report[name]=dict(
                commits=len(rows),exits=len(exits),
                residual=max(c["residual"] for c in check),
                spread=max(c["spread"] for c in check),
                min_margin=min(c["margin"] for c in exits),
                min_radius=min(c["min_radius"] for c in exits),
                last_median_radius=mean(c["median_radius"] for c in last),
                old_max=max(c.get("old_max",0.) for c in exits),
                max_kkt=max(c.get("kkt_shift",0.) for c in exits),
                largest_ratio=max(c.get("ratio",0.) for c in exits),
                energy_ratio=mean(c.get("ratio",1.) for c in exits),
                nonvacuous=sum(c["bound"]<1. for c in exits),
                last_bound=mean(c["bound"] for c in last),
                last_debt=mean(c["debt"]/c["n"] for c in last),
                mismatch=sum(r.get("batch_mismatch",0) for r in end),
                max_moment_bytes=max(x["moment_bytes"] for x in end))
    def fmt(c,k):
        s=f"{mean(x[k] for x in c):.2f}"
        if k=="acc":
            s+=f" ± {stdev(x[k] for x in c):.2f}"
        return s
    with open(out/"tables.md","a") as f:
        for key,values in m.items():
            if key.endswith(("/centered","/shadow")):
                f.write("|"+key+"|"+"|".join(fmt(values,k) for k in keys)+"|\n")
    return report


def evaluate(folder):
    cfg=read(folder/"lock.json")
    out=folder/"results"
    m,_=readall(folder,cfg)
    stats=inspect(out,cfg,m)
    target="anchored/raw"
    def diff(x,y):
        cols={k:[u[k]-v[k] for u,v in zip(m[x],m[y])] for k in keys}
        return {k:dict(mean_ci=interval(v),positive=sum(x>0 for x in v),delta=v) for k,v in cols.items()}
    paired={k:diff(target,k) for k in m if k!=target}
    for other in ("dual","fixed","silent","offline","bare","frozen"):
        for head in ("within","linear"):
            paired["matched "+other+"/"+head]=diff("anchored/"+head,other+"/"+head)
    paired["head only"]=diff("dual/shadow","dual/raw")
    def val(a,k,index=0):
        return paired[a][k]["mean_ci"][index]
    r=stats["anchored"]
    solve=r["min_margin"]>=2*math.log(9)-1.e-4 and r["min_radius"]>0 and r["old_max"]<=1.e-4
    solve=solve and r["spread"]<=1.e-4 and r["max_kkt"]<1.e-7 and r["largest_ratio"]<=1.+1.e-7
    raw=all(val("dual/raw",k)>=v for k,v in dict(acc=2,aaa=1,last=2,plasticity=2,old=-1).items())
    adam=all(val("adam/raw",k)>=v for k,v in dict(acc=2,aaa=1,old=2,last=-1,plasticity=-1).items())
    shadow=val("dual/shadow","acc")>=.5 and val("dual/shadow","aaa")>0
    matched="matched dual/linear"
    shared=val(matched,"acc")>=.5 and val(matched,"aaa")>0
    preservation=min(val(matched,k) for k in ("acc","aaa"))>=-.5
    frozen=val("frozen/linear","acc")>=2 and val("frozen/linear","aaa")>0
    supported={k:all(val(k+"/raw",s)>0 for s in ("acc","aaa")) for k in ("fixed","bare","silent")}
    qualifies=solve and raw and adam and preservation and frozen and (shadow or shared)
    if cfg.get("confirm"):
        qualifies=qualifies and val("dual/raw","acc",1)>0 and (
            (cfg["shadow"] and shadow and val("dual/shadow","acc",1)>0) or
            (cfg["shared"] and shared and val(matched,"acc",1)>0))
    data=dict(solve=solve,raw=raw,adam=adam,preservation=preservation,frozen=frozen,
              shadow=shadow,shared=shared,qualifies=qualifies,supported=supported)
    for name,obj in (("decision",data),("paired",paired),("geometry",stats)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(data)
    print(stats["anchored"])


if __name__=="__main__":
    evaluate(Path(__file__).resolve().parent)
