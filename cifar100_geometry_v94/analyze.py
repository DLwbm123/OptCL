"""Aggregate entire fresh-order screens or confirmations, never partial arms."""
from pathlib import Path
from statistics import mean,stdev
import sys
import csv
import json
import numpy as np

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"response_optimizer"))
from statistics_tools import recalculate,interval

keys=("acc","aaa","af","old","last","plasticity","within","cross")
read=lambda p:json.loads(p.read_text())


def readall(folder,cfg):
    m={}
    out=folder/"results"
    dirs={}
    rows=[]
    for order,seed in cfg["pairs"]:
        cls=np.random.default_rng(order).permutation(100).reshape(10,10).tolist()
        check={}
        for name in cfg["arms"]:
            obj=read(out/f"{seed}-{name}.json")
            assert (obj["arm"],obj["order"],obj["seed"],obj["split"])==(name,order,seed,"development")
            assert obj["classes"]==cls and len(obj["stages"])==10
            assert set(obj["matrices"])==({"linear","within","raw"} if name!="frozen" else {"linear","within"})
            if name in ("pair","internal","uniform","dual"):
                assert all(len(s["checks"])==15 and max(r["kkt"] for r in s["checks"])<1.e-6 for s in obj["stages"])
                if name!="dual":
                    checks=[r for s in obj["stages"][1:] for r in s["checks"]]
                    assert len(checks)==135 and min(r["scale"] for r in checks)>0
                    assert all(np.isfinite(r["accepted"]) and r["accepted"]>=-1.e-7 for r in checks)
                    dirs.setdefault(name,[]).append(np.array([r["a"] for r in checks]))
            stages=obj["stages"]
            t=sum(s["train"] for s in stages)
            peak=max(s["peak"] for s in stages)/1.e6
            size=max(s["state"] for s in stages)/1.e6
            for k,v in obj["matrices"].items():
                rec=recalculate(v)
                if name in ("pair","dual","internal","uniform"):
                    assert check.setdefault(k,v[0])==v[0]
                assert all(abs(rec[j]-obj["endpoints"][k][j])<1.e-7 for j in rec)
                full=name+"/"+k
                m.setdefault(full,[]).append(rec)
                rows.append([order,seed,name,k,*[rec[j] for j in keys],t,size,peak])
    with open(out/"individual.csv","w",newline="") as fd:
        w=csv.writer(fd,lineterminator="\n")
        w.writerow(["order","seed","arm","head",*keys,"train_seconds","state_MB","peak_MB"])
        w.writerows(rows)
    lines=["# 训练文件留出集的逐方案表现","","ACC 列为各序列均值和样本标准差。其他列为均值，AF 单位为百分点，其余为百分数。","","|方法与读出|ACC ± SD|AAA|AF|旧组|第十组|当前均值|组内|跨组错误|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,cases in m.items():
        meanrow=[f"{mean(v[key] for v in cases):.2f}" for key in keys]
        meanrow[0]+=f" ± {stdev(v['acc'] for v in cases):.2f}"
        lines.append("|"+name+"|"+"|".join(meanrow)+"|")
    (out/"tables.md").write_text("\n".join(lines)+"\n")
    return m,dirs


def evaluate(folder):
    cfg=read(folder/"lock.json")
    out=folder/"results"
    m,dirs=readall(folder,cfg)
    primary=cfg["primary"]
    a=primary+"/"+cfg["head"]
    def diff(u,v):
        cols={k:[x[k]-y[k] for x,y in zip(m[u],m[v])] for k in keys}
        return {k:dict(mean_ci=interval(v),positive=sum(x>0 for x in v),delta=v) for k,v in cols.items()}
    paired={k:diff(a,k) for k in m if k!=a}
    for arm in cfg["arms"]:
        paired[arm+" change of readout"]=diff(arm+"/linear",arm+"/within")
    def value(name,key,i=0):
        return paired[name][key]["mean_ci"][i]
    v=lambda key:value("dual/linear",key)
    accuracy=v("acc")>=.5 and v("aaa")>0 and min(v("last"),v("plasticity"))>=-1.
    learning=v("last")>=2 and v("plasticity")>=.5 and min(v("acc"),v("aaa"))>=-.3
    test=all(value("adam/raw",k)>0 for k in ("acc","aaa")) and value("adam/raw","old")>=2.
    plastic=all(value("adam/raw",k)>=-1. for k in ("last","plasticity"))
    frozen=value("frozen/linear","acc")>=2 and value("frozen/linear","aaa")>0
    fixed=all(value(n+"/linear",k)>0 for n in ("profile","offline") for k in ("acc","aaa"))
    directed=all(value(n+"/linear",k)>0 for n in ("uniform","internal") for k in ("acc","aaa"))
    action={k:float(np.abs(np.array(v)-np.array(dirs["pair"])).mean()) for k,v in dirs.items() if k!="pair"}
    qualify=(accuracy or learning) and test and frozen and plastic
    if cfg.get("confirm"):
        qualify=qualify and value("frozen/linear","acc",1)>0 and (
            (cfg["accuracy"] and accuracy and value("dual/linear","acc",1)>0) or
            (cfg["learning"] and learning and value("dual/linear","last",1)>0))
    data=dict(accuracy=accuracy,learning=learning,frozen=frozen,retention=test,plasticity=plastic,
              qualifies=qualify,fixed=fixed,directed=directed,mean_abs_move=action)
    (out/"decision.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    (out/"paired.json").write_text(json.dumps(paired,indent=2,allow_nan=False)+"\n")
    print(data)


if __name__=="__main__":
    evaluate(Path(__file__).resolve().parent)
