"""Paired, no-replay endpoint rotations. All actions sealed before B and development readout."""
from pathlib import Path
import runpy
import sys
import torch
from torch.nn import functional as F
import orbit
import memory

parent=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(parent/"transfer_joint_v159c"))
prior=runpy.run_path(str(parent/"transfer_joint_v159c"/"train.py"))
flow=prior["flow"]
shared=flow["shared"]
origin=shared["prior"]
from step import now,flat,write,norm,source
from summary_state import top_factor,new_losses
from scoring import measuring,batches
from signed import prepare

J="joint_net"
H="integer_repair"


def reference(cfg,i):
    args=source["read"](parent/cfg["reuse"]/"lock.json")
    assert cfg["settings"]==args["settings"] and cfg["steps"]==args["steps"]
    assert cfg["gate"]["positive_models"]==cfg["gate"]["positive_orders"]==2
    args["pairs"]=cfg["pairs"]
    args["arms"]=args["arms"][:args["source_arms"]]+[J]
    args["boundary"].update(terms=[J],joint={J:"net"},screen={},gradients=["net","teacher_ce"])
    assert args["gate"]["primary"]==J
    return args


def panel(t,ids,new,q=None):
    # Gradients are evaluated at J, before any new action has been written.
    track=(q is not None)
    storage={name:origin["blank"](t) for name in ("within","outside","teacher")} if track else {}
    start=0
    count=0
    total=0.
    with measuring(t),torch.set_grad_enabled(track):
        for z,y in batches(t,ids):
            z=z.float()
            assert torch.isfinite(z).all()
            count+=int((z.argmax(1)==y).sum())
            total+=float(F.cross_entropy(z.detach(),y,reduction="sum"))
            if track:
                inside,outside=new_losses(z,y,new)
                old,prob=q
                teacher=-(prob[start:start+len(y)]*z.log_softmax(1).index_select(1,old)).sum()
                for key,val in (("within",inside.sum()),("outside",outside.sum()),("teacher",teacher)):
                    origin["accumulate"](storage[key],val/len(ids),t.matrices,key!="teacher")
            start+=len(y)
    assert start==len(ids)
    return dict(correct=count,n=start,ce=total/start),{k:flat(v) for k,v in storage.items()}


def choose(t,sketch,fixed,ids,old,new,cfg):
    incumbent=fixed[J]
    d=incumbent-t.anchor[t.mask]
    space=orbit.Orbit(t.matrices,d,cfg["block"])
    risk=memory.Risk(sketch,memory.readout(t),old,new,d)
    q=prepare(t,ids,old,shared["oldrun"]["examples"],measuring)
    write(t.matrices,incumbent)
    initial,grads=panel(t,ids,new,q)
    costs={k:space.pullback(v) for k,v in grads.items()}
    del grads
    predicted={}
    for key in ("target","stationary","pressure"):
        g,predicted[key]=risk.gradient(key)
        costs[key]=space.pullback(g)
    del g
    stamps=dict(start=initial,proxy=predicted,steps={},
                shift_ratio=norm(risk.center)/max(norm(sketch.means),1.e-20))
    for name,terms in cfg["goals"].items():
        k,info=orbit.common({term:costs[term] for term in terms})
        fixed[name]=incumbent
        log=[]
        own=next((x for x in terms if x in predicted),None)
        chosen=0.
        if info["lower"]>0.:
            for deg in cfg["angles"]:
                motion,orth=space.change(k,deg)
                candidate=incumbent+motion.float()
                actual=candidate-incumbent
                err=abs(norm((d+actual).double())/norm(d.double())-1.)
                assert torch.isfinite(actual).all() and err<1.e-5
                dx=sketch.action(actual)
                change={key:float(risk.value(key,dx))-v for key,v in predicted.items()}
                write(t.matrices,candidate)
                point,_=panel(t,ids,new)
                ok=(point["correct"]>=initial["correct"]-cfg["allow_miss"]
                    and point["ce"]<=initial["ce"]+cfg["delta_ce"]
                    and (own is None or change[own]<=0.))
                log.append(dict(degrees=deg,orth=orth,norm_error=err,relative=norm(actual)/norm(d),
                                change=change,accepted=ok,**point))
                if ok:
                    fixed[name]=candidate
                    chosen=deg
                    break
        stamps["steps"][name]=dict(degrees=chosen,proof=info,trials=log)
    write(t.matrices,fixed["base"])
    return stamps


@torch.no_grad()
def audit(t,weights,old,new,parts):
    # This function is called strictly after all weights have been selected.
    valid=(t.task.valid if t.text else t.task.seq.valid)
    items={"old":(valid[0],new,old,True),"new":(valid[1],old,new,True),
           "check":(parts[1],old,new,False)}
    seen=torch.cat((old,new)).sort().values
    report={}
    reference_flags={}
    with measuring(t):
        for k,w in weights.items():
            write(t.matrices,w)
            row={}
            for section,(ids,opponent,local,dev) in items.items():
                losses=[]
                answers=[]
                for z,y in batches(t,ids,dev=dev):
                    z=z.float()
                    rivals=z.index_select(1,opponent)
                    true=z.gather(1,y[:,None]).squeeze(1)
                    losses.append(F.softplus(rivals.logsumexp(1)-true))
                    pred=z.argmax(1)
                    internal=local[z[:,local].argmax(1)]==y
                    pair=seen[z[:,seen].argmax(1)]==y
                    out=~torch.isin(pred,seen)
                    other=torch.isin(pred,opponent)
                    correct=pred==y
                    blocked=internal&~correct
                    answers.append(torch.stack([correct,internal,pair,blocked,out,other,
                                                internal&other],1))
                flags=torch.cat(answers)
                ref=reference_flags.setdefault(section,flags)
                values=dict(n=len(flags),pressure=float(torch.cat(losses).double().mean()))
                for j,label in enumerate(("correct","within","restricted","blocked","outside","other","stolen")):
                    v=flags[:,j]
                    values[label]=int(v.sum())
                    values[label+"_won"]=int((v&~ref[:,j]).sum())
                    values[label+"_lost"]=int((ref[:,j]&~v).sum())
                assert values["correct"]+values["blocked"]==values["within"]
                row[section]=values
            report[k]=row
    return report


def run(i,cfg,selector=choose):
    torch.cuda.reset_peak_memory_stats()
    start=now()
    t=source["Task"](i,reference(cfg,i))
    old=shared["oldrun"]["columns"](t)
    assert [t.order,t.seed]==cfg["pairs"][(i-1)//3]
    if t.text:
        del t.task.panel_ids
    tic=now()
    mem=origin["collect"](t,old)
    mem.full_static=None
    extra=now()
    sketch,stats=memory.collect(t,old,cfg,batches,measuring,top_factor)
    assert torch.equal(flat(t.ps),t.anchor)
    ready=now()
    print("ready",i,round(ready-start,1),flush=True)
    t.start()
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    else:
        entry={id(p):w.view_as(p) for p,w in zip(t.ps,t.anchor.split([p.numel() for p in t.ps]))}
        assert all(torch.equal(p[:10],entry[id(p)][:10]) for p in t.model.fc.parameters())
        del entry
    del t.opt
    new=t.task.by_order[15:30].sort().values if t.text else old+10
    assert not torch.isin(old,new).any()
    parts=t.check[:len(t.check)//2],t.check[len(t.check)//2:]
    valid=(t.task.valid if t.text else t.task.seq.valid)[1]
    assert len(parts[0])==len(parts[1])==(120 if t.text else 150)
    sections=[set(ids.tolist()) for ids in (*parts,t.fit,valid)]
    assert len(set.union(*sections))==sum(map(len,sections))
    prepare_time=now()
    ref,plan,ingredients=prior["select"](t,mem,parts[0],old,new)
    fixed={k:ref[k] for k in (J,"base",H)}
    old_bytes=plan["memory"]["bytes"]
    del mem,ref,ingredients,plan,t.response
    search=now()
    stamps=selector(t,sketch,fixed,parts[0],old,new,cfg)
    del sketch
    versions={k:p._version for k,p in fixed.items()}
    sealed=now()
    print("locked",i,round(sealed-start,1),flush=True)
    try:
        scores=audit(t,fixed,old,new,parts)
    finally:
        write(t.matrices,fixed["base"])
    assert all(w._version==versions[k] for k,w in fixed.items())
    assert torch.equal(flat(t.matrices),fixed["base"])
    return dict(i=i,kind=t.kind,seed=t.seed,order=t.order,steps=t.steps,split="development",
        initial=t.initial,actions=stamps,arms=scores,sketch=stats,old_bytes=old_bytes,
        seconds=now()-start,collect_seconds=extra-tic,sketch_seconds=ready-extra,
        parent_seconds=search-prepare_time,choose_seconds=sealed-search,audit_seconds=now()-sealed,
        peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
