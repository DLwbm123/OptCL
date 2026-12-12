"""Score compressed deployment only after the entire development cohort has finished."""
from pathlib import Path
from statistics import mean,median
import sys
import csv
import math
import json
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"response_optimizer"))
from statistics_tools import collect,delta,interval,write_tables

MODES=("selected","uniform","single")
KEYS=("acc","aaa","af","plasticity","old","last")


def get(path):
    return json.loads(path.read_text())


def save(path,data):
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")


def audit(data,cfg):
    codes=[]
    costs=[]
    for order,seed in cfg["pairs"]:
        trial={a:get(data/f"{seed}-{a}.json") for a in cfg["arms"]}
        expected=np.random.default_rng(order).permutation(100).reshape(10,10).tolist()
        ref=trial["dual"]["stages"]
        for arm,item in trial.items():
            assert item["classes"]==expected and item["steps"]==cfg["step_count"]
            stages=item["stages"]
            assert len(stages)==10
            dur=sum(s["train"] for s in stages)
            backup=max(s["standby"] for s in stages[:-1])
            extra=max(s["standby"]+s["retained"]+s["readout_one"] for s in stages[:-1])
            read=undo=0.
            if arm in MODES or arm=="dual":
                assert stages[0]["standby"]==0
                assert all(row[0]==trial["dual"]["matrices"][h][0] for h,row in item["matrices"].items())
            if arm in MODES:
                q=(cfg["backbone"]+255)//256
                b=36*q+(0 if arm=="single" else 40*(q//4))
                assert backup==b+4*5130
                for t,(s,full) in enumerate(zip(stages,ref),1):
                    assert len(s["checks"])==len(full["checks"])==15
                    for i,j in zip(s["checks"],full["checks"]):
                        assert {k:v for k,v in i.items() if k!="undo"}==j
                    if t==1:
                        continue
                    r=s["checks"][-1]["undo"]
                    assert r["restored"] and r["settled"] and r["n"]==cfg["backbone"]
                    assert s["standby"]==backup and r["bytes"]==b
                    assert 0<=r["distortion"]<=r["one"]<=r["energy"]
                    assert r["best_gain"]>=r["uniform_gain"]-1.e-12
                    gain=r[{"selected":"best_gain","uniform":"uniform_gain"}[arm]] if arm!="single" else 0.
                    assert math.isclose(r["one"]-gain,r["distortion"],rel_tol=1.e-8,abs_tol=1.e-12)
                    codes.append(dict(order=order,seed=seed,arm=arm,stage=t,**r))
                    read+=r["encode_seconds"]
                    undo+=r["restore_seconds"]
            if arm=="dual":
                assert backup==4*(cfg["backbone"]+5130)
            costs.append(dict(order=order,seed=seed,arm=arm,train=dur,encode=read,restore=undo,
                              seconds=dur+undo,backup=backup,total=extra,
                              peak=max(s["peak"] for s in stages)))
        for t in range(1,10):
            a,b,c=[trial[arm]["stages"][t]["checks"][-1]["undo"] for arm in MODES]
            for k in ("energy","one","naive_wrong","naive_distortion"):
                assert a[k]==b[k]==c[k]
            assert a["distortion"]<=b["distortion"]+1e-12<=c["distortion"]+2e-12
    return codes,costs


def evaluate(root):
    data=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(data/"lock.json") and cfg["frozen"]
    assert {f"{seed}-{a}.json" for _,seed in cfg["pairs"] for a in cfg["arms"]}=={
        p.name for p in data.glob("??????-*.json")}
    m,c=collect(data,cfg["pairs"],cfg["arms"],transports=cfg["transports"])
    codes,costs=audit(data,cfg)
    for name,rows in (("undo",codes),("cost",costs)):
        with (data/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    assert len(codes)==27*len(cfg["pairs"])
    main="selected/within"
    comparisons=[("selected/"+h,a+"/"+h,KEYS) for h in ("within","raw")
                 for a in cfg["arms"] if a!="selected"]
    comparisons.append((main,"adam/raw",KEYS))
    write_tables(data,cfg["pairs"],m,c,comparisons,"临时部署和精确恢复的配对结果")
    paired={l+" vs "+r:{k:interval(delta(m,l,r,k)) for k in columns} for l,r,columns in comparisons}
    save(data/"paired.json",paired)
    summary={}
    for a in cfg["arms"]:
        cs=[r for r in costs if r["arm"]==a]
        d=summary[a]=dict(backup=max(r["backup"] for r in cs),bytes=max(r["total"] for r in cs),
                          peak=max(r["peak"] for r in cs),seconds=median(r["seconds"] for r in cs))
        if a in MODES:
            rows=[r for r in codes if r["arm"]==a]
            d.update(restorations=len(rows),corrected=sum(r["n"] for r in rows),
                     naive_mismatch=int(sum(r["naive_wrong"] for r in rows)),
                     encode=median(r["encode"] for r in cs),restore=median(r["restore"] for r in cs))
            for k in ("distortion","dot","written","naive_distortion"):
                d[k]=sum(r[k] for r in rows)/sum(r["energy"] for r in rows)
    save(data/"cost.json",summary)
    def compare(right,key="acc",h="within",pos=0):
        return paired["selected/"+h+" vs "+right][key][pos]
    effects={arm:all(compare(arm+"/within",k)>0 for k in ("acc","aaa"))
             for arm in ("uniform","single","offline")}
    compact=summary["selected"]
    overhead=compact["seconds"]/summary["dual"]["seconds"]
    gain=compact["distortion"]<summary["uniform"]["distortion"]<summary["single"]["distortion"]
    size=compact["backup"]<cfg["capacity_bytes"] and compact["bytes"]<summary["dual"]["bytes"]
    comparable=(min(compare("dual/within",k) for k in ("acc","aaa"))>=-.3 and
                min(compare("dual/within",k) for k in ("old","last","plasticity"))>=-1 and
                compare("dual/within","af")<=1 and
                min(compare("dual/raw",k,"raw") for k in ("acc","aaa"))>=-.5)
    retains=(compare("block/within","last")>=2 and compare("block/within","plasticity")>=.5 and
             min(compare("block/within",k) for k in ("acc","aaa"))>=-1)
    baseline=(compare("adam/raw")>=2 and compare("adam/raw","aaa")>0 and compare("adam/raw","old")>=2)
    confirmed=(compare("dual/within",pos=1)>-.5 and compare("block/within","last",pos=1)>0.)
    accurate=all(compare("adam/raw",k)>=-1 for k in ("plasticity","last"))
    passed=size and gain and comparable and retains and baseline and overhead<=1.15
    outcome=dict(qualifies=passed and (confirmed or not cfg["confirm"]),size=size,
                 relative_duration=overhead,distortion_order=gain,comparable=comparable,
                 retains=retains,baseline=baseline,additional_intervals=confirmed,
                 new_class_vs_adam=accurate,component_effects=effects)
    save(data/"decision.json",outcome)
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    evaluate(HERE)
