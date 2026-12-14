from pathlib import Path
import sys
import runpy
import numpy as np
import torch
from recovery import target,admissible,limits

parent=Path(__file__).resolve().parent.parent/"transfer_exchange_v158"
sys.path.insert(0,str(parent))
shared=runpy.run_path(str(parent/"train.py"))
from allocation import values,utility,allocate
from geometry import exact_plane_gains
from calibrate import actions,halves,PlaneCosts,peak,total
from retained import recover
from step import source,flat,dot,norm,now
from scoring import batches,measuring

oldrun,prior,last=[shared[k] for k in ("oldrun","prior","last")]
assess,half_signals=[shared[k] for k in ("assess","half_signals")]


def correction(t,panel,new,dev):
    state=prior["blank"](t)
    missed=0
    with measuring(t),torch.enable_grad():
        for z,y in batches(t,panel,dev=dev):
            loss,mask=target(z.float(),y,new)
            missed+=int(mask.sum())
            prior["accumulate"](state,loss/len(panel),t.matrices)
    return flat(state),missed


def held(t,parts,valid,fixed,new):
    report={}
    for key,ids in (("check",parts[1]),("new",valid)):
        grad,n=correction(t,ids,new,True)
        report[key]=dict(missed=n,raw={k:-dot(grad,v-fixed["base"]) for k,v in fixed.items()})
    return report


def select(t,mem,ids,old,new,polish=None,extend=None):
    cfg=t.cfg
    refined=cfg["solver"].get("refine",{})
    assert not refined or polish is not None
    w=flat(t.matrices)
    drift=w-t.anchor[t.mask]
    _,guard=oldrun["signals"](t)
    first,second=prior["legacy"]["directions"](t,ids)
    signals=dict(teacher=first,new=second,**last["protect"](t,ids,old,new))
    signals["memory"],stats=recover(mem,t.matrices,drift)
    flow={}
    for k,panel in zip(("L","R"),halves(ids,len(new))):
        for term,g in zip(("teacher","new","cross"),half_signals(t,panel,old,new)):
            signals[term+k]=g
        signals["repair"+k],flow[k]=correction(t,panel,new,False)
    costs=PlaneCosts(t.matrices,drift,signals,guard,t.steps%2==0,cfg["angle"])
    options,bounds,meta,_=actions(costs,dict(cfg,arms=cfg["arms"][:7]),t.seed)
    mask=costs.allowed
    axis=costs.axes
    zero=np.zeros(len(mask),dtype=np.int64)
    chosen={"base":zero}
    weights={"base":w}
    records={}
    def propose(name,ix,enabled=True):
        v,info=assess(w,drift,guard,signals,axis,costs.chord(ix))
        g=info["gain"]
        valid=enabled and info["native"]<=0 and (name=="fixed" or min(g["teacher"],g["new"])>=0)
        fallback="base"
        if name not in options:
            fallback=refined.get(name,"pool")
            rule=refined.get(name,name)
            if rule!="free":
                valid=valid and g["teacher"]>=reference["teacher"] and admissible(rule,g,reference)
        records[name]=dict(**info,accepted=valid,fallback="none" if valid else fallback)
        chosen[name]=ix if valid else chosen[fallback]
        weights[name]=v if valid else weights[fallback]
    for name,ix in options.items():
        propose(name,ix)
    ref=chosen["pool"]
    reference=records["pool"]["gain"] if records["pool"]["accepted"] else {k:0. for k in signals}
    start=now()
    raw=exact_plane_gains(costs,w,signals)
    raw["pooled"]=(raw["crossL"]+raw["crossR"])*.5
    raw["repair"]=(raw["repairL"]+raw["repairR"])*.5
    gap=np.abs(raw["crossL"]-raw["crossR"])*.5
    names=["teacher","new","memory","safe_in","pooled","repairL","repairR","repair"]
    cap={k:peak(raw[k],mask) for k in names[:5]}
    for k in names[5:]:
        cap[k]=float(np.where(mask,np.abs(raw[k]),0.).max(1).sum())
    score=np.stack([raw[k]/(cap[k] or 1.) for k in names])
    score[4]-=gap/(cap["pooled"] or 1.)
    before=values(score,ref)
    row=np.arange(len(mask))
    baseline=score[0,row,ref]
    assert cfg["solver"]["repair_retention"]==cfg["solver"]["teacher_retention"]==1.
    stamp=now()
    proof={}
    degenerate=min(cap[k] for k in names[:5])<=0
    stop=cfg["source_arms"] if extend is not None else len(cfg["arms"])
    for name in cfg["arms"][7:stop]:
        rule=refined.get(name,name)
        allow=mask.copy()
        if rule=="local":
            allow &= score[0]>=baseline[:,None]
        warm=[chosen["worst"]]
        if rule=="free":
            warm.append(zero)
        if rule=="exchange":
            warm.append(chosen["local"])
        if rule in ("full_new","split_repair","repair"):
            warm.extend([chosen["local"],chosen["exchange"]])
        if name in refined:
            warm.insert(0,chosen[rule])
        tick=now()
        if degenerate:
            ix,cert=ref,{}
        else:
            ix,cert=allocate(score,allow,ref,limits(rule,before),cfg["solver"],warm,
                refine=polish if name in refined else None)
            if name in refined and utility(values(score,ix))<=utility(values(score,chosen[rule]))+1.e-13:
                ix=chosen[rule]
        proof[name]=dict(**cert,seconds=now()-tick,degenerate=degenerate)
        propose(name,ix,not degenerate)
    done=now()
    for name,rec in records.items():
        ix=chosen[name]
        step=weights[name]-w
        realized={k:-dot(signals[k],step) for k in names if k not in ("pooled","repair")}
        realized["repair"]=(realized["repairL"]+realized["repairR"])*.5
        err=max(abs(realized[k]-total(raw[k],ix)) for k in realized)
        assert err<1.e-7*(1.+max(abs(v) for v in realized.values()))
        motion=score[0,row,ix]-baseline
        gains=values(score,ix)
        rec.update(written=realized,active=int((ix!=0).sum()),changed=int((ix!=ref).sum()),
            changed_parent=int((ix!=chosen["exchange"]).sum()),numeric_error=err,
            written_norm=norm(step),release=float(np.maximum(-motion,0).sum()),
            restore=float(np.maximum(motion,0).sum()),robust=float(gains[4]),
            objective=float(utility(gains)),mean_cross=total(raw["pooled"],ix)/(cap["pooled"] or 1.))
        if name in proof and name!="free":
            assert realized["teacher"]>=reference["teacher"] and admissible(refined.get(name,name),realized,reference)
        if name in refined:
            assert rec["objective"]>=records[refined[name]]["objective"]-1.e-10
        if name=="local":
            assert (motion>=0).all()
    plan=dict(records=records,bounds=proof,legacy=bounds,capacity=cap,planes=len(mask),missed=flow,
              memory=stats,drift=norm(drift),calibration=meta,pricing_s=stamp-start,allocation_s=done-stamp)
    if extend is not None:
        extend(t,ids,new,w,drift,guard,signals,costs,chosen,weights,score,plan)
    assert list(weights)==cfg["arms"] and torch.equal(w,flat(t.matrices))
    return weights,plan,(axis,mask,signals["crossL"],signals["crossR"])


def run(i,cfg):
    return shared["run"](i,cfg,select=select,audit=held)


if __name__=="__main__":
    source["execute"](run)
