"""Recreate the old diagonal, then decompose it using two separately trained restrictions."""
from pathlib import Path
from statistics import mean,stdev
import sys
import math
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from transfer_study_v104.analyze import get,write,table,recalculate
from transfer_study_v116.analyze import probe,response_size
source=root.parent/"transfer_study_v116"/"results"


def assay(cfg,folder):
    refcfg=get(source/"lock.json")
    assert all(cfg[k]==refcfg[k] for k in ("pairs","tasks","language","keys","metric"))
    assert cfg==get(folder/"lock.json") and cfg["frozen"] and cfg["study"]=="language"
    paths={x.name for x in folder.glob("language-*.json")}
    assert paths=={f"language-{seed}-{a}.json" for o,seed in cfg["pairs"] for a in cfg["arms"]}
    measurements,probes,rows,splits=[],[],[],[]
    for order,seed in cfg["pairs"]:
        scores={}
        original=get(source/f"language-{seed}-joint.json")
        first=original["matrices"]["raw"][0]
        for arm in ("base","joint","outer","inner","sham","random","step"):
            live=arm in cfg["arms"]
            rec=get((folder if live else source)/f"language-{seed}-{arm}.json")
            assert (rec["arm"],rec["setting"],rec["seed"],rec["order"],rec["split"])==(
                arm,"language",seed,order,"development")
            assert rec["classes"]==np.random.default_rng(order).permutation(150).reshape(10,15).tolist()
            assert rec["steps"]==114 and rec["train_per_task"]==1200 and rec["eval_per_task"]==300
            assert rec["trainable"]==311296 and len(rec["stages"])==10
            matrix=rec["matrices"]["raw"]
            assert matrix[0]==first
            if arm=="joint":
                assert matrix==original["matrices"]["raw"]
            values=recalculate(matrix)
            for key,v in rec["endpoints"]["raw"].items():
                assert abs(values[key]-v)<1.e-8
            values.update(t2=matrix[1][1]["seen"],acquisition=mean(row[-1]["seen"] for row in matrix[1:]))
            log=[]
            for t,s in enumerate(rec["stages"],1):
                tracked=t>1 and arm!="base"
                assert s["updates"]==(114 if tracked else 0)
                assert s["train"]>0. and s["evaluate"]>0. and s["peak"]>0
                assert len(s["checks"])==(3 if tracked else 0)
                assert s["retained"]==(response_size(t,"language") if arm!="base" else 0)
                if t==1:
                    assert s["probe"] is None
                    continue
                z=probe(matrix,t,s["probe"])
                probes.append(dict(order=order,seed=seed,arm=arm,task=t,**z))
                if not live:
                    continue
                for ep,check in enumerate(s["checks"],1):
                    assert all(math.isfinite(x) for x in check.values())
                    assert check["dim_T"]==113664 and check["dim_R"]==1920*(t-1)
                    if arm=="joint":
                        saved=original["stages"][t-1]["checks"][ep-1]
                        assert all(check[k]==v for k,v in saved.items())
                    log.append(dict(order=order,seed=seed,arm=arm,task=t,epoch=ep,**check))
            scores[arm]=values
            row=dict(order=order,seed=seed,arm=arm,origin=126 if live else 116,**values,
                     seconds=sum(s["train"] for s in rec["stages"]),
                     peak_mib=max(s["peak"] for s in rec["stages"])/2**20)
            rows.append(row)
            if live:
                assert len(log)==27
                measurements+=log
                finals=[r for r in log if r["epoch"]==3]
                for k in ("T","R"):
                    den=sum(r["uncorrected_"+k] for r in finals)
                    assert den>0.
                    values[k+"_motion"]=math.sqrt(sum(r["actual_"+k] for r in finals)/den)
        for kind,i,j in (("centroid","inner","joint"),("random","sham","random")):
            x0,xT,xR,xP=[scores[a]["acquisition"] for a in ("base","outer",i,j)]
            lost=x0-xP
            costT=.5*(x0-xT+xR-xP)
            costR=.5*(x0-xR+xT-xP)
            assert abs(lost-costT-costR)<1.e-9
            splits.append(dict(order=order,seed=seed,keys=kind,
                               acquisition_none=x0,acquisition_T=xT,acquisition_R=xR,acquisition_both=xP,
                               total_loss=lost,T_loss=costT,R_loss=costR,interaction=x0-xT-xR+xP,
                               share=costT/lost if lost>0. else 0.,
                               T_motion_joint=scores["joint"]["T_motion"],T_motion_outer=scores["outer"]["T_motion"],
                               T_motion_inner=scores["inner"]["T_motion"],R_motion_joint=scores["joint"]["R_motion"],
                               R_motion_inner=scores["inner"]["R_motion"],T_motion_sham=scores["sham"]["T_motion"]))
    return rows,measurements,probes,splits


def main():
    cfg=get(root/"lock.json")
    folder=root/"results"
    rows,checks,probes,parts=assay(cfg,folder)
    assert (len(rows),len(checks),len(probes),len(parts))==(21,324,189,6)
    for name,records in (("individual",rows),("checks",checks),("transitions",probes),("parts",parts)):
        table(folder/(name+".csv"),records)
    main=[e for e in parts if e["keys"]=="centroid"]
    signals=all(e["total_loss"]>0 and e["share"]>=cfg["minimum_share"]
                and e["T_motion_joint"]<=cfg["maximum_motion"]
                and e["T_motion_joint"]<e["T_motion_inner"] for e in main)
    maxima={k:max(r[k] for r in checks) for k in ("pieces","composition","rounding","radius","gain_error")}
    valid=(max(maxima["pieces"],maxima["composition"])<=1.e-4 and maxima["rounding"]<=.005 and
           maxima["radius"]<=1.005 and maxima["gain_error"]<=.005 and min(z["slack"] for z in checks)>=-.01)
    means={}
    for arm in ("base","joint","outer","inner","sham","random","step"):
        subset=[r for r in rows if r["arm"]==arm]
        assert len(subset)==3
        means[arm]={k:mean(r[k] for r in subset) for k in (
            "acquisition","t2","acc","aaa","af","old","last","plasticity","seconds","peak_mib")}
        means[arm]["sd"]=stdev(r["acc"] for r in subset)
    gain=lambda k:means["inner"][k]-means["base"][k]
    useful=(gain("acc")>=1 and gain("aaa")>0 and gain("af")<=-.5 and gain("old")>=1
            and min(gain("last"),gain("plasticity"))>=-1
            and all(means["inner"][k]>means["sham"][k] for k in ("acc","aaa","old")))
    result=dict(numerical=valid,obstruction=signals,retention=useful,
                qualifies=valid and signals and useful,maximum=maxima,minimum_slack=min(z["slack"] for z in checks),
                mean_share=mean(e["share"] for e in main),means=means)
    write(folder/"decision.json",result)
    print({k:v for k,v in result.items() if k!="means"})
    for k,r in means.items():
        print(k,*(round(x,3) for x in r.values()))


if __name__=="__main__":
    main()
