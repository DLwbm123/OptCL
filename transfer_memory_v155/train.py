"""One shared trajectory, class aggregates at the switch, then sealed endpoint proposals."""
import runpy
import torch
from torch.nn import functional as F

from decision import PlaneCosts,root
from summary_state import Summary,negative_margin,lookup,new_losses,compare_boundary

legacy=runpy.run_path(str(root/"transfer_cone_v154/train.py"))
oldrun=legacy["oldrun"]
from step import source,write,flat,dot,norm,now
from scoring import readout,batches,measuring


def accumulate(dst,loss,params,retain=False):
    for p,g in zip(dst,torch.autograd.grad(loss,params,retain_graph=retain)):
        p.add_(g)


def blank(t):
    return [torch.zeros_like(p) for p in t.matrices]


def collect(t,old):
    """Last operation of task 1. No inputs, sample indices or predictions in the return."""
    assert t.cfg["rank"]==1
    mem=Summary(t.cfg["power"])
    ids=(t.task.fit if t.text else t.task.seq.fit)[0]
    if t.text:
        target=t.task.targets[torch.as_tensor(ids,device=old.device)]
    else:
        target=t.task.seq.lut[t.task.seq.train.y[ids]]
    with measuring(t):
        for code in old:
            take=target==code
            group=ids[take.cpu().numpy() if t.text else take]
            assert len(group)==(80 if t.text else 450)
            score=torch.zeros((),device=old.device)
            grad=blank(t)
            for z,y in batches(t,group):
                assert (y==code).all()
                m=negative_margin(z.float()[:,old],lookup(y,old)).sum()/len(group)
                score.add_(m.detach())
                accumulate(grad,m,t.matrices)
            mem.record(score,grad)
    assert torch.equal(flat(t.ps),t.anchor)
    return mem


def panel_gradients(t,ids,old,new):
    pool={k:blank(t) for k in ("teacher","new","proxy","within","outside")}
    with measuring(t):
        for x,y in oldrun["examples"](t,ids):
            q=t.teacher(x,y).float().index_select(1,old)
            assert (q.sum(1)>0).all()
            q=q/q.sum(1,keepdim=True)
            raw,labels=t.predict(x,y)
            z=raw.float()
            inside,outside=new_losses(z,labels,new)
            losses=dict(teacher=-(q*z.log_softmax(1).index_select(1,old)).sum(),
                        new=F.cross_entropy(z,labels,reduction="sum"),
                        proxy=-(q*z[:,old].log_softmax(1)).sum(),
                        within=inside.sum(),outside=outside.sum())
            for k,v in losses.items():
                accumulate(pool[k],v/len(ids),t.matrices,k!="outside")
    return {k:flat(v) for k,v in pool.items()}


def lock(t,mem,ids,old,new):
    cfg=t.cfg
    w=flat(t.matrices)
    drift=w-t.anchor[t.mask]
    _,guard=oldrun["signals"](t)
    signals=panel_gradients(t,ids,old,new)
    recovered,stats,prior,estimate=mem.recover(t.matrices,drift,t.seed+cfg["seed_offset"])
    signals.update(recovered)
    costs=PlaneCosts(t.matrices,drift,signals,guard,t.steps%2==0,cfg["angle"])
    choices,bounds=costs.solve(cfg)
    assert list(choices)==cfg["arms"][1:]
    weights={"base":w}
    records={}
    for name,ix in choices.items():
        u=costs.chord(ix)
        proposed=w+costs.axes.change(u).float()
        step=proposed-w
        assert torch.isfinite(proposed).all()
        native=dot(guard,step)
        gain={k:-dot(v,step) for k,v in signals.items()}
        fraction={k:v/costs.scalars[k] if costs.scalars[k]>0 else None for k,v in gain.items()}
        terms=cfg["channels"].get(name,["teacher","new"])
        accepted=native<=0 and (name=="fixed" or all(gain[k]>=0 for k in terms))
        weights[name]=proposed if accepted else w
        err=abs(norm(drift.double()+step)/norm(drift)-1.)
        assert err<1.e-5
        records[name]=dict(accepted=accepted,active=int((ix!=0).sum()),norm_error=err,
                           native=native,proposed=norm(u),actual=norm(weights[name]-w),
                           gain=gain,fraction=fraction)
    assert torch.equal(w,flat(t.matrices))
    plan=dict(records=records,bounds=bounds,capacity=costs.scalars,planes=len(costs.cap),
              memory=stats,drift=norm(drift))
    return weights,plan,(signals,costs.axes,prior,estimate)


def audit(t,old,signals,axes,prior,estimate,weights):
    """Read-only diagnostic. No old development gradients are passed to the planner."""
    ids=(t.task.valid if t.text else t.task.seq.valid)[0]
    sums=torch.zeros_like(prior)
    numbers=torch.zeros_like(prior)
    grad=blank(t)
    with measuring(t):
        for z,y in batches(t,ids,dev=True):
            local=lookup(y,old)
            h=z.float().index_select(1,old)
            sums.scatter_add_(0,local,negative_margin(h.detach(),local))
            numbers.scatter_add_(0,local,torch.ones_like(local,dtype=sums.dtype))
            accumulate(grad,F.cross_entropy(h,local,reduction="sum")/len(ids),t.matrices)
    assert numbers.min()==numbers.max() and numbers.sum()==len(ids)
    actual=sums/numbers
    target=flat(grad)
    tangent=axes.tangent(target)
    cos=legacy["cosine"]
    data={k:dict(raw=cos(g,target),plane=cos(axes.tangent(g),tangent))
          for k,g in signals.items()}
    gains={k:-dot(target,v-weights["base"]) for k,v in weights.items()}
    return dict(cosines=data,conditional_gain=gains,
                prior_mae=float((prior-actual).abs().mean()),
                forecast_mae=float((estimate-actual).abs().mean()),
                agreement=float(((estimate-prior)*(actual-prior)>0).float().mean()),
                drift_on_dev=float((actual-prior).mean()))


@torch.no_grad()
def evaluate(t,weights,parts,old,new):
    ref=None
    ref_flags={}
    out={}
    valid=t.task.valid if t.text else t.task.seq.valid
    sets=dict(risk=parts[0],check=parts[1],new=valid[1])
    for name,w in weights.items():
        write(t.matrices,w)
        scores,obs=readout(t,parts,ref)
        if ref is None:
            ref=obs
        with measuring(t):
            for key,ids in sets.items():
                flags=torch.cat([compare_boundary(z.float(),y,old,new)
                                 for z,y in batches(t,ids,dev=key=="new")])
                assert torch.equal(flags[:,0],obs[key][1]) and torch.equal(flags[:,1],obs[key][2])
                baseline=ref_flags.setdefault(key,flags)
                for j,label in enumerate(("within","cross","vs_old"),1):
                    cur,prev=flags[:,j],baseline[:,j]
                    scores[key].update({label:int(cur.sum()),label+"_won":int((~prev&cur).sum()),
                                        label+"_lost":int((prev&~cur).sum())})
                wrong=baseline[:,0]&~flags[:,0]
                for code,mask in (("in_only",~flags[:,1]&flags[:,2]),
                                  ("out_only",flags[:,1]&~flags[:,2]),
                                  ("both",~flags[:,1]&~flags[:,2])):
                    scores[key][code]=int((wrong&mask).sum())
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
