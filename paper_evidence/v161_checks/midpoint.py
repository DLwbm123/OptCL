"""Predict recorded half-step feasibility from two endpoints, without model or score access."""
from pathlib import Path
from statistics import mean
import csv
import json
import math

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
groups={"exploration":"transfer_backward_v161d","new_orders":"transfer_recheck_v161e"}
keys=("teacher","pressure")


def save(stem,rows):
    with (out/(stem+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def value(test,key):
    assert test["prefix"]
    last=test["path"][-1]
    return last[key] if key=="teacher" else last["change"][key]


def predict(step,ref):
    joint=step["proposals"][-1]
    full=step["alternatives"][0]
    assert joint["accepted"] and full["share"]==1 and full["prefix"]
    assert joint["tilt"]==full["tilt"]==step["tilt"]
    pred={}
    for key in keys:
        u=step["proof"]
        s=step["solution"]
        assert abs(u["scale"][key]-s["scale"][key])<1.e-10*max(1.,s["scale"][key])
        scale=math.radians(step["tilt"])*s["scale"][key]
        m0=ref[key]-value(joint,key)
        m1=ref[key]-value(full,key)
        assert m0>=0
        pred[key+"_joint"]=m0
        pred[key+"_full"]=m1
        pred[key+"_first_order"]=step["slack"][key]+scale*(u["derivative"][key]+s["gains"][key])/2
        pred[key+"_chord"]=(m0+m1)/2
    return pred


def inspect(stage,dirname):
    folder=root/dirname
    cfg=json.loads((folder/"lock.json").read_text())
    assert cfg["blend"]==[1,.5,.25] and cfg["plans"]["budget"]=="budget"
    rows=[]
    omitted=[]
    visited=0
    for i in range(1,len(cfg["pairs"])*3+1):
        if i%3==0:
            continue
        entry=json.loads((folder/"results"/f"pair-{i:02d}.json").read_text())
        assert [entry["order"],entry["seed"]]==cfg["pairs"][(i-1)//3]
        a=entry["actions"]
        for step in a["sweeps"]["budget"]["history"]:
            visited+=1
            tag=dict(stage=stage,order=entry["order"],seed=entry["seed"],kind=entry["kind"],
                     position=step["position"],tilt=step["tilt"])
            choices=step["alternatives"]
            reason=None
            if not choices:
                reason="no_conditional_trial"
            elif not choices[0]["prefix"]:
                reason="full_failed_prefix"
            elif choices[0]["accepted"]:
                reason="full_already_accepted"
            elif len(choices)<2:
                raise ValueError("missing recorded half trial")
            elif not choices[1]["prefix"]:
                reason="half_failed_prefix"
            if reason:
                omitted.append(dict(**tag,reason=reason))
                continue
            ref=dict(teacher=a["final"]["teacher"],
                     pressure=a["steps"]["plain"]["trials"][0]["change"]["pressure"])
            pred=predict(step,ref)
            t=choices[1]
            assert t["share"]==.5 and t["tilt"]==step["tilt"]
            for k in keys:
                pred[k+"_actual"]=ref[k]-value(t,k)
            for method in ("first_order","chord","actual"):
                pred["pass_"+method]=int(all(pred[k+"_"+method]>=0 for k in keys))
            assert pred["pass_actual"]==int(t["accepted"])
            rows.append(dict(**tag,**pred))
    assert len(rows)+len(omitted)==visited
    summary=[]
    for kind in ("vision","cnn","transformer"):
        r=[x for x in rows if kind=="vision" or x["kind"]==kind]
        excluded=[x for x in omitted if kind=="vision" or x["kind"]==kind]
        for method in ("first_order","chord"):
            def matches(pred,target):
                return sum(z["pass_"+method]==pred and z["pass_actual"]==target for z in r)
            maes={k+"_mae":mean(abs(x[k+"_"+method]-x[k+"_actual"]) for x in r) for k in keys}
            summary.append(dict(stage=stage,kind=kind,prediction=method,eligible=len(r),omitted=len(excluded),
                actual_pass=matches(1,1)+matches(0,1),correct=matches(1,1)+matches(0,0),
                false_accept=matches(1,0),false_reject=matches(0,1),**maes))
    return rows,omitted,summary


if __name__=="__main__":
    rows=[]
    omitted=[]
    summary=[]
    for stage,folder in groups.items():
        if stage=="new_orders" and not (root/folder/"results"/"decision.json").is_file():
            continue
        a,b,c=inspect(stage,folder)
        rows.extend(a)
        omitted.extend(b)
        summary.extend(c)
    save("midpoints",rows)
    save("midpoint_summary",summary)
    with (out/"omitted_positions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,["stage","order","seed","kind","position","tilt","reason"],lineterminator="\n")
        w.writeheader()
        w.writerows(omitted)
