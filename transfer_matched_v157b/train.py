"""Fresh-stream check. Reuse frozen panel construction and readouts without editing v157."""
import runpy
import torch
from matching import main_dir,choices as actions,diagnostic_actions
from calibrate import halves,total,PlaneCosts
from retained import recover
shared=runpy.run_path(str(main_dir/"train.py"))
oldrun=shared["oldrun"]
prior,last=shared["prior"],shared["last"]
half_signals,transfer,evaluate=[shared[k] for k in ("half_signals","transfer","evaluate")]
from step import source,flat,write,dot,norm,now


def lock(t,mem,ids,old,new):
    cfg=t.cfg
    w=flat(t.matrices)
    drift=w-t.anchor[t.mask]
    _,guard=oldrun["signals"](t)
    first,second=prior["legacy"]["directions"](t,ids)
    signals=dict(teacher=first,new=second,**last["protect"](t,ids,old,new))
    signals["memory"],stats=recover(mem,t.matrices,drift)
    begin=now()
    for k,panel in zip(("L","R"),halves(ids,len(new))):
        for term,d in zip(("teacher","new","cross"),half_signals(t,panel,old,new)):
            signals[term+k]=d
    half_time=now()-begin
    costs=PlaneCosts(t.matrices,drift,signals,guard,t.steps%2==0,cfg["angle"])
    choices,bounds,meta,deb=actions(costs,cfg,t.seed)
    cos=prior["legacy"]["cosine"]
    meta.update(cosine=cos(signals["crossL"],signals["crossR"]),
                tangent=cos(costs.axes.tangent(signals["crossL"]),costs.axes.tangent(signals["crossR"])),
                half_seconds=half_time)
    weights={"base":w}
    records={}
    for name,ix in choices.items():
        chord=costs.chord(ix)
        proposed=w+costs.axes.change(chord).float()
        step=proposed-w
        assert torch.isfinite(proposed).all()
        native=dot(guard,step)
        gains={k:-dot(v,step) for k,v in signals.items()}
        pooled=.5*(gains["crossL"]+gains["crossR"])
        debit=total(deb[name],ix) if name in deb else 0.
        frac={k:v/costs.scalars[k] if costs.scalars[k]>0 else None for k,v in gains.items()}
        if name in deb:
            frac["effective"]=(pooled-debit)/meta["capacity"] if meta["capacity"] else None
        else:
            frac["effective"]=frac["safe_out"]
        accepted=native<=0 and (name=="fixed" or min(gains["teacher"],gains["new"])>=0.)
        weights[name]=proposed if accepted else w
        err=abs(norm(drift.double()+step)/norm(drift)-1.)
        assert err<1.e-5
        records[name]=dict(accepted=accepted,active=int((ix!=0).sum()),norm_error=err,
                 native=native,actual=norm(weights[name]-w),fraction=frac,debit=debit,
                 pooled=pooled,vs_pool=int((ix!=choices["pool"]).sum()),
                 vs_reference=int((ix!=choices["maximin"]).sum()))
    matched,geo=diagnostic_actions(costs,choices,records,w,drift,guard,signals,cfg)
    weights.update(matched)
    assert torch.equal(w,flat(t.matrices))
    plan=dict(records=records,bounds=bounds,capacity=costs.scalars,planes=len(costs.cap),
              memory=stats,drift=norm(drift),calibration=meta,geometry=geo)
    return weights,plan,(costs.axes,costs.allowed,signals["crossL"],signals["crossR"])


def run(i,cfg):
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
    fixed,plan,ingredients=lock(t,mem,parts[0],old,new)
    assert list(fixed)==cfg["arms"]
    stamp={k:w._version for k,w in fixed.items()}
    sealed=now()
    print("locked",i,flush=True)
    diag=transfer(t,parts,fixed,new,*ingredients)
    del ingredients,mem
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
