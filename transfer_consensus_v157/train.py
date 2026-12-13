"""Collect old summaries, fit T2 once, calibrate within panel A, and seal all actions."""
import math
import runpy
import numpy as np
import torch
from torch.nn import functional as F

from calibrate import actions,halves,total,peak,winners,prev,PlaneCosts

last=runpy.run_path(str(prev/"train.py"))
prior=last["prior"]
oldrun=last["oldrun"]
from scoring import measuring,batches,readout
from step import source,flat,write,dot,norm,now
from summary_state import compare_boundary
from retained import recover


def half_signals(t,ids,old,new):
    storage=[prior["blank"](t) for _ in range(3)]
    counts=torch.zeros_like(new)
    with measuring(t):
        for x,y in oldrun["examples"](t,ids):
            q=t.teacher(x,y).float().index_select(1,old)
            assert (q.sum(1)>0).all()
            q=q/q.sum(1,keepdim=True)
            raw,labels=t.predict(x,y)
            counts.add_((labels[:,None]==new).sum(0))
            z=raw.float()
            terms=(-(q*z.log_softmax(1).index_select(1,old)).sum(),
                   F.cross_entropy(z,labels,reduction="sum"),
                   winners(z,labels,new)[1][0].sum())
            for j,term in enumerate(terms):
                prior["accumulate"](storage[j],term/len(ids),t.matrices,j!=2)
    assert counts.sum()==len(ids) and counts.max()-counts.min()<=1
    return [flat(g) for g in storage]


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
    assert torch.equal(w,flat(t.matrices))
    plan=dict(records=records,bounds=bounds,capacity=costs.scalars,planes=len(costs.cap),
              memory=stats,drift=norm(drift),calibration=meta)
    return weights,plan,(costs.axes,costs.allowed,signals["crossL"],signals["crossR"])


def cross_gradient(t,ids,new,dev):
    grad=prior["blank"](t)
    count=0
    with measuring(t):
        for raw,y in batches(t,ids,dev=dev):
            z=raw.float()
            loss,won=winners(z,y,new)[1]
            count+=int(won.sum())
            prior["accumulate"](grad,loss.sum()/len(ids),t.matrices)
    return flat(grad),count


def transfer(t,parts,weights,new,axes,allowed,left,right):
    """Read-only diagnostics after locking all branches, with no path back to lock()."""
    valid=(t.task.valid if t.text else t.task.seq.valid)[1]
    cos=prior["legacy"]["cosine"]
    angle=math.radians(t.cfg["angle"])
    result={}
    for k,ids in (("check",parts[1]),("new",valid)):
        g,count=cross_gradient(t,ids,new,k=="new")
        even,odd=axes.components(g)
        e=(1.-math.cos(angle))*even
        o=math.sin(angle)*odd
        mat=torch.stack((torch.zeros_like(e),e-o,e+o),1).cpu().numpy()
        capacity=peak(mat,allowed)
        raw={a:-dot(g,w-weights["base"]) for a,w in weights.items()}
        fractions={a:v/capacity if capacity else 0. for a,v in raw.items()}
        result[k]=dict(capacity=capacity,originally_won=count,raw=raw,fractions=fractions,
            cosine=cos(left+right,g),tangent=cos(axes.tangent(left+right),axes.tangent(g)))
    return result


@torch.no_grad()
def evaluate(t,weights,parts,old,new):
    ref=None
    winning={}
    out={}
    valid=t.task.valid if t.text else t.task.seq.valid
    sets=dict(risk=parts[0],check=parts[1],new=valid[1],old=valid[0])
    for name,w in weights.items():
        write(t.matrices,w)
        scores,obs=readout(t,parts,ref)
        if ref is None:
            ref=obs
        with measuring(t):
            for key,ids in sets.items():
                other,local=(new,old) if key=="old" else (old,new)
                masks,losses=[],[]
                for raw,y in batches(t,ids,dev=key in ("old","new")):
                    z=raw.float()
                    masks.append(compare_boundary(z,y,other,local))
                    rival=z.index_fill(1,local,-torch.inf).max(1).values
                    losses.append(F.softplus(rival-z.gather(1,y[:,None]).flatten()))
                flags=torch.cat(masks)
                assert torch.equal(flags[:,0],obs[key][1]) and torch.equal(flags[:,1],obs[key][2])
                initial=winning.setdefault(key,flags)
                item=scores[key]
                last_label="vs_new" if key=="old" else "vs_old"
                for j,label in enumerate(("within","cross",last_label),1):
                    cur,before=flags[:,j],initial[:,j]
                    item.update({label:int(cur.sum()),label+"_won":int((~before&cur).sum()),
                                 label+"_lost":int((before&~cur).sum())})
                wrong=initial[:,0]&~flags[:,0]
                for code,mask in (("in_only",~flags[:,1]&flags[:,2]),
                                  ("out_only",flags[:,1]&~flags[:,2]),
                                  ("both",~flags[:,1]&~flags[:,2])):
                    item[code]=int((wrong&mask).sum())
                item["cross_loss"]=float((torch.cat(losses).double()*initial[:,2]).mean())
        out[name]=scores
    return out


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
