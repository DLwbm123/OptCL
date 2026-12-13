"""Select writeback directions using only task-switch summaries and current samples."""
from pathlib import Path
import sys
import runpy
import numpy as np
import torch
from torch.nn import functional as F

from allocation import allocate,values,utility
from geometry import exact_plane_gains

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_matched_v157b"))
from matching import main_dir,controls
from calibrate import actions,halves,PlaneCosts,peak,total
from retained import recover
shared=runpy.run_path(str(main_dir/"train.py"))
oldrun,prior,last=[shared[k] for k in ("oldrun","prior","last")]
half_signals,transfer,evaluate=[shared[k] for k in ("half_signals","transfer","evaluate")]
from step import source,flat,write,dot,norm,now
from scoring import batches,measuring


def assess(w,delta,guard,signals,axes,x):
    proposed=w+axes.change(x).float()
    assert torch.isfinite(proposed).all()
    step=proposed-w
    native=dot(guard,step)
    gain={k:-dot(v,step) for k,v in signals.items()}
    err=abs(norm(delta.double()+step)/norm(delta)-1.)
    assert err<1.e-5
    return proposed,dict(native=native,actual=norm(step),gain=gain,norm_error=err)


def lock(t,mem,ids,old,new):
    cfg=t.cfg
    w=flat(t.matrices)
    drift=w-t.anchor[t.mask]
    _,guard=oldrun["signals"](t)
    first,second=prior["legacy"]["directions"](t,ids)
    signals=dict(teacher=first,new=second,**last["protect"](t,ids,old,new))
    signals["memory"],stats=recover(mem,t.matrices,drift)
    for k,panel in zip(("L","R"),halves(ids,len(new))):
        for term,g in zip(("teacher","new","cross"),half_signals(t,panel,old,new)):
            signals[term+k]=g
    costs=PlaneCosts(t.matrices,drift,signals,guard,t.steps%2==0,cfg["angle"])
    prefix=cfg["arms"][:7]
    options,original_bounds,meta,_=actions(costs,dict(cfg,arms=prefix),t.seed)
    mask=costs.allowed
    axis=costs.axes
    zero=np.zeros(len(mask),dtype=np.int64)
    chosen={"base":zero}
    weights={"base":w}
    records={}
    for name,ix in options.items():
        proposed,info=assess(w,drift,guard,signals,axis,costs.chord(ix))
        g=info["gain"]
        accepted=info["native"]<=0 and (name=="fixed" or min(g["teacher"],g["new"])>=0)
        chosen[name]=ix if accepted else zero
        weights[name]=proposed if accepted else w
        records[name]=dict(**info,accepted=accepted,fallback="none" if accepted else "base")
    ref=chosen["pool"]
    ref_g=records["pool"]["gain"] if records["pool"]["accepted"] else {k:0. for k in signals}
    start=now()
    raw=exact_plane_gains(costs,w,signals)
    p=(raw["crossL"]+raw["crossR"])/2
    gap=np.abs(raw["crossL"]-raw["crossR"])/2
    raw["pooled"]=p
    for key in ("newL","newR"):
        del raw[key]
    names=["teacher","new","memory","safe_in","pooled","teacherL","teacherR"]
    cap={k:peak(raw[k],mask) for k in names}
    scale=np.array([cap[k] for k in names])[:,None,None]
    unit=np.stack([raw[k] for k in names])/np.where(scale>0,scale,1.)
    extra,control=controls(gap,costs.cap.cpu().numpy(),axis.lengths,ref,
                           t.seed+cfg["permutation_offset"])
    meta.update(control)
    sample=now()
    bound={}
    before=values(unit,ref)
    row=np.arange(len(mask))
    baseline=unit[0,row,ref]
    assert cfg["solver"]["teacher_retention"]==1.
    for name in cfg["arms"][7:]:
        debit=extra[name] if name in ("permuted","length") else gap
        score=unit.copy()
        score[4]-=debit/(cap["pooled"] or 1.)
        admissible=mask.copy()
        if name=="local":
            admissible &= score[0]>=baseline[:,None]
        floors={0:0. if name=="free" else float(before[0]),1:0.}
        if name=="joint":
            floors[2]=float(before[2])
        if name=="split_teacher":
            floors.update({k:float(before[k]) for k in (5,6)})
        warm=[chosen["worst"]]
        if name=="free":
            warm.append(zero)
        if name=="exchange":
            warm.append(chosen["local"])
        degenerate=min(cap[k] for k in names[:(7 if name=="split_teacher" else 5)])<=0.
        tick=now()
        if degenerate:
            ix,proof=ref,{}
        else:
            ix,proof=allocate(score,admissible,ref,floors,cfg["solver"],warm)
        proof.update(seconds=now()-tick,degenerate=degenerate)
        bound[name]=proof
        proposed,info=assess(w,drift,guard,signals,axis,costs.chord(ix))
        g=info["gain"]
        required=[] if name=="free" else ["teacher"]
        if name=="joint":
            required.append("memory")
        if name=="split_teacher":
            required.extend(["teacherL","teacherR"])
        accept=(not degenerate and info["native"]<=0 and min(g["teacher"],g["new"])>=0
                and all(g[k]>=ref_g[k] for k in required))
        chosen[name]=ix if accept else ref
        weights[name]=proposed if accept else weights["pool"]
        records[name]=dict(**info,accepted=accept,fallback="none" if accept else "pool")
    after=now()
    robust=unit.copy()
    robust[4]-=gap/(cap["pooled"] or 1.)
    for name,ix in list(chosen.items())[1:]:
        rec=records[name]
        step=weights[name]-w
        realized={k:-dot(signals[k],step) for k in names if k!="pooled"}
        err=max(abs(realized[k]-total(raw[k],ix)) for k in realized)
        assert err<1.e-7*(1.+max(abs(v) for v in realized.values()))
        motion=unit[0,row,ix]-baseline
        gains=values(robust,ix)
        paid=extra[name] if name in ("length","permuted") else gap
        specific=gains.copy()
        specific[4]=total(p-paid,ix)/(cap["pooled"] or 1.)
        rec.update(written=realized,active=int((ix!=0).sum()),changed=int((ix!=ref).sum()),
              written_norm=norm(step),numeric_error=err,release=float(np.maximum(-motion,0).sum()),
              restore=float(np.maximum(motion,0).sum()),robust=float(gains[4]),
              robust_objective=float(utility(gains)),objective=float(utility(specific)),
              strength=total(paid,ix),mean_cross=total(p,ix)/(cap["pooled"] or 1.))
        if name in bound and name!="free":
            assert realized["teacher"]>=ref_g["teacher"]
        if name=="local":
            assert (motion>=0).all()
    assert list(weights)==cfg["arms"] and torch.equal(w,flat(t.matrices))
    plan=dict(records=records,bounds=bound,legacy=original_bounds,capacity=cap,planes=len(costs.cap),
              memory=stats,drift=norm(drift),calibration=meta,pricing_s=sample-start,
              allocation_s=after-sample)
    return weights,plan,(axis,mask,signals["crossL"],signals["crossR"])


def held_old(t,weights):
    """Gradient of the full old development loss, evaluated only after all choices are sealed."""
    valid=(t.task.valid if t.text else t.task.seq.valid)[0]
    storage=prior["blank"](t)
    with measuring(t):
        for z,y in batches(t,valid,dev=True):
            loss=F.cross_entropy(z.float(),y,reduction="sum")/len(valid)
            prior["accumulate"](storage,loss,t.matrices)
    g=flat(storage)
    return {name:-dot(g,v-weights["base"]) for name,v in weights.items()}


def run(i,cfg,select=lock,audit=None):
    torch.cuda.reset_peak_memory_stats()
    first=now()
    t=source["Task"](i,cfg)
    old=oldrun["columns"](t)
    new=t.task.by_order[15:30].sort().values if t.text else old+10
    assert not torch.isin(old,new).any()
    if t.text:
        del t.task.panel_ids
    before=now()
    mem=prior["collect"](t,old)
    mem.full_static=None  # Discard the optional dense T1 control before T2.
    after=now()
    print("ready",i,flush=True)
    t.start()
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    else:
        entry={id(p):w.view_as(p) for p,w in zip(t.ps,t.anchor.split([p.numel() for p in t.ps]))}
        assert all(torch.equal(p[:10],entry[id(p)][:10]) for p in t.model.fc.parameters())
    assert set(t.fit.tolist()).isdisjoint(t.check.tolist())
    parts=t.check[:len(t.check)//2],t.check[len(t.check)//2:]
    assert len(parts[0])==len(parts[1]) and set(parts[0].tolist()).isdisjoint(parts[1].tolist())
    valid=(t.task.valid if t.text else t.task.seq.valid)[1]
    assert set(valid.tolist()).isdisjoint(t.check.tolist())
    assert set(valid.tolist()).isdisjoint(t.fit.tolist())
    del t.opt
    start=now()
    fixed,plan,ingredients=select(t,mem,parts[0],old,new)
    assert list(fixed)==cfg["arms"]
    stamp={k:w._version for k,w in fixed.items()}
    sealed=now()
    print("locked",i,flush=True)
    diag=transfer(t,parts,fixed,new,*ingredients)
    del ingredients,mem
    diag["old_linear"]=held_old(t,fixed)
    if audit is not None:
        diag["supplement"]=audit(t,parts,valid,fixed,new)
    assert torch.equal(flat(t.matrices),fixed["base"])
    try:
        scores=evaluate(t,fixed,parts,old,new)
    finally:
        write(t.matrices,fixed["base"])
    assert all(w._version==stamp[k] for k,w in fixed.items())
    assert torch.equal(flat(t.matrices),fixed["base"])
    for key in ("check","new"):
        assert scores["base"][key]["cross"]==diag[key]["originally_won"]
    end=now()
    return dict(i=i,kind=t.kind,seed=t.seed,order=t.order,steps=t.steps,split="development",
                initial=t.initial,plan=plan,diagnostics=diag,arms=scores,seconds=end-first,
                collect_seconds=after-before,choose_seconds=sealed-start,audit_seconds=end-sealed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
