"""One-sided endpoint experiment with all choices locked before the independent readouts."""
import runpy
import torch

from hinge import prior_dir,PlaneCosts,actions,winners

prior=runpy.run_path(str(prior_dir/"train.py"))
collect,audit,evaluate=prior["collect"],prior["audit"],prior["evaluate"]
oldrun=prior["oldrun"]
from step import source,write,flat,dot,norm,now
from scoring import batches,measuring
from summary_state import compare_boundary


def protect(t,ids,old,new):
    storage=[prior["blank"](t) for _ in range(2)]
    with measuring(t):
        for z,y in batches(t,ids):
            z=z.float()
            pair=winners(z,y,new)
            with torch.no_grad():
                truth=compare_boundary(z,y,old,new)
                assert all(torch.equal(truth[:,j+1],item[1]) for j,item in enumerate(pair))
            for j,(loss,_) in enumerate(pair):
                prior["accumulate"](storage[j],loss.sum()/len(ids),t.matrices,j==0)
    return dict(safe_in=flat(storage[0]),safe_out=flat(storage[1]))


def lock(t,mem,ids,old,new):
    cfg=t.cfg
    w=flat(t.matrices)
    drift=w-t.anchor[t.mask]
    _,guard=oldrun["signals"](t)
    signals=prior["panel_gradients"](t,ids,old,new)
    signals.update(protect(t,ids,old,new))
    recovered,stats,prior_scores,estimate=mem.recover(t.matrices,drift,t.seed+cfg["seed_offset"])
    signals.update(recovered)
    costs=PlaneCosts(t.matrices,drift,signals,guard,t.steps%2==0,cfg["angle"])
    choices,bounds=actions(costs,cfg)
    weights={"base":w}
    records={}
    for name,ix in choices.items():
        u=costs.chord(ix)
        proposed=w+costs.axes.change(u).float()
        step=proposed-w
        assert torch.isfinite(proposed).all()
        native=dot(guard,step)
        gains={k:-dot(v,step) for k,v in signals.items()}
        fraction={k:v/costs.scalars[k] if costs.scalars[k]>0 else None for k,v in gains.items()}
        required=["teacher","new"]
        if name=="equal":
            required+=cfg["channels"][name]
        accept=native<=0 and (name=="fixed" or all(gains[k]>=0 for k in required))
        weights[name]=proposed if accept else w
        err=abs(norm(drift.double()+step)/norm(drift)-1.)
        assert err<1.e-5
        records[name]=dict(accepted=accept,active=int((ix!=0).sum()),norm_error=err,
                           native=native,proposed=norm(u),actual=norm(weights[name]-w),
                           gain=gains,fraction=fraction,
                           vs_reference=int((ix!=choices["maximin"]).sum()))
    assert torch.equal(w,flat(t.matrices))
    plan=dict(records=records,bounds=bounds,capacity=costs.scalars,planes=len(costs.cap),
              memory=stats,drift=norm(drift))
    return weights,plan,(signals,costs.axes,prior_scores,estimate)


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
    mem=collect(t,old)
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
    del t.opt
    start=now()
    fixed,plan,ingredients=lock(t,mem,parts[0],old,new)
    assert list(fixed)==cfg["arms"]
    stamp={k:w._version for k,w in fixed.items()}
    sealed=now()
    print("locked",i,flush=True)
    diag=audit(t,old,*ingredients,fixed)
    del ingredients,mem
    assert torch.equal(flat(t.matrices),fixed["base"])
    try:
        scores=evaluate(t,fixed,parts,old,new)
    finally:
        write(t.matrices,fixed["base"])
    assert all(w._version==stamp[k] for k,w in fixed.items())
    assert torch.equal(flat(t.matrices),fixed["base"])
    end=now()
    return dict(i=i,kind=t.kind,seed=t.seed,order=t.order,steps=t.steps,split="development",
                initial=t.initial,plan=plan,diagnostics=diag,arms=scores,seconds=end-first,
                collect_seconds=after-before,choose_seconds=sealed-start,audit_seconds=end-sealed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
