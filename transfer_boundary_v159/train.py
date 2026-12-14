"""Selected rotations see A only. No data-dependent decisions after the lock."""
from pathlib import Path
import sys
import runpy
import numpy as np
import torch
from boundary import borders,objective,stats,accept,order

root=Path(__file__).resolve().parent
parent=root.parent/"transfer_integer_v158c"
sys.path.insert(0,str(parent))
base=runpy.run_path(str(parent/"train.py"))
previous=base["prior"]
shared=previous["shared"]
from step import flat,dot,norm,write,now,source
from scoring import batches,measuring
from geometry import exact_plane_gains
from allocation import values,utility
from direction import metric,search

H="integer_repair"
P="pool"


def pin_width(t,ids):
    if not t.text:
        return 0
    task=t.task
    width=int(task.lens[ids].max())
    allowed=set(ids.tolist())
    normal=task.scores
    last=normal.__func__.__globals__["last_scores"]
    def fixed(index):
        if not set(index.tolist()).issubset(allowed):
            return normal(index)
        ix=torch.as_tensor(index,device=task.device)
        return last(task.model,task.tokens[ix,:width],task.lengths[ix]),task.targets[ix]
    task.scores=fixed
    return width


def merge(chunks):
    return tuple(torch.cat(x) for x in zip(*chunks))


def read_panel(t,ids,new,dev,origin=None,energy=0.,differentiate=False):
    derivatives={}
    state=previous["prior"]
    pieces=[]
    terms=[]
    index=0
    with measuring(t),torch.set_grad_enabled(differentiate):
        for z,y in batches(t,ids,dev):
            if origin is None:
                pieces.append(borders(z,y,new))
            else:
                before=tuple(s[index:index+len(y)] for s in origin)
                current,losses=objective(z,y,new,before)
                if hasattr(t,"extra_losses"):
                    losses.update(t.extra_losses.net_losses(before,current,losses))
                    if hasattr(t,"teacher_panel"):
                        losses["teacher_ce"]=t.extra_losses.teacher_score(t.teacher_panel,z,index)
                if hasattr(t,"response"):
                    losses.update(t.response(current,index,losses))
                if differentiate:
                    cfg=t.cfg["boundary"]
                    active=[(name,loss) for name,loss in losses.items() if name in cfg.get("gradients",cfg["terms"])]
                    for k,(name,loss) in enumerate(active):
                        if name not in derivatives:
                            derivatives[name]=state["blank"](t)
                        state["accumulate"](derivatives[name],loss.sum()/len(ids),t.matrices,k!=len(active)-1)
                pieces.append(tuple(x.detach() for x in current))
                terms.append({k:v.detach() for k,v in losses.items()})
            index+=len(y)
    assert index==len(ids)
    current=merge(pieces)
    if origin is None:
        return current
    quantities={k:torch.cat([r[k] for r in terms]) for k in terms[0]}
    return stats(origin,current,quantities,energy),{k:flat(g) for k,g in derivatives.items()}


def held(t,parts,valid,fixed,new):
    report={}
    base_w=fixed["base"]
    use=["base",P,H,*t.cfg["arms"][t.cfg["source_arms"]:]]
    try:
        for k,ids,dev in (("check",parts[1],False),("new",valid,True)):
            write(t.matrices,base_w)
            initial=read_panel(t,ids,new,dev)
            if hasattr(t,"response"):
                write(t.matrices,fixed[H])
                t.response.set_reference(read_panel(t,ids,new,dev))
            report[k]={}
            for name in use:
                write(t.matrices,fixed[name])
                summary,_=read_panel(t,ids,new,dev,initial)
                report[k][name]=summary
    finally:
        write(t.matrices,base_w)
    return report


def extend(t,ids,new,w,drift,guard,signals,costs,chosen,weights,unit,plan):
    cfg=t.cfg
    settings=cfg["boundary"]
    mask=costs.allowed
    axis=costs.axes
    ixh,ixp=chosen[H],chosen[P]
    row=np.arange(len(mask))
    records=plan["records"]
    parent=records[H]
    ref=records[P]
    meta={}
    plan["finite"]=meta
    before=values(unit,ixh)
    anchor=values(unit,ixp)
    assert parent["written"]["teacher"]>=ref["written"]["teacher"]
    assert parent["written"]["repair"]>=ref["written"]["repair"]
    energy,dist=metric(costs,w,weights[H])
    baseline=float(energy[row,ixh].sum())
    assert abs(baseline-parent["written_norm"]**2)<1.e-7*(1.+baseline)
    assert dist[row,ixh].sum()==0.
    start=now()
    assert torch.equal(flat(t.matrices),w)
    origin=read_panel(t,ids,new,False)
    def measure(v,grad=False):
        write(t.matrices,v)
        return read_panel(t,ids,new,False,origin,norm(v-w)**2,grad)
    if hasattr(t,"response"):
        write(t.matrices,weights[H])
        meta["directions"]=t.response.fit(origin,read_panel(t,ids,new,False))
        meta["unrotated"],_=measure(w)
    meta["pool"],_=measure(weights[P])
    meta["parent"],grads=measure(weights[H],True)
    gains=exact_plane_gains(costs,w,grads)
    del grads
    gains["energy"]=-energy
    meta["gradient_seconds"]=now()-start
    meta["trials"]={}
    meta["selected"]={}
    center=meta["parent"]
    def trial(ix,radius):
        if (ix==ixh).all():
            return weights[H],dict(parent),dict(center)
        v,rec=shared["assess"](w,drift,guard,signals,axis,costs.chord(ix))
        g=rec["gain"]
        actual={k:g[k] for k in ref["written"] if k!="repair"}
        actual["repair"]=(g["repairL"]+g["repairR"])*.5
        y=values(unit,ix)
        travel=norm(v-weights[H])**2
        assert abs(travel-float(dist[row,ix].sum()))<1.e-7*(1.+travel)
        feasible=(actual["teacher"]>=ref["written"]["teacher"] and
                  actual["repair"]>=ref["written"]["repair"] and
                  actual["new"]>=min(ref["written"]["new"],parent["written"]["new"]) and
                  rec["native"]<=0 and travel<=baseline*radius**2+1.e-11 and
                  all(y[j]>=min(0.,anchor[j],before[j])-1.e-11 for j in (2,3,4)))
        if not feasible:
            return None,None,None
        measured,_=measure(v)
        motion=unit[0,row,ix]-unit[0,row,ixp]
        rec.update(written=actual,written_norm=rec["actual"],accepted=True,fallback="none",
            active=int((ix!=0).sum()),changed=int((ix!=ixp).sum()),changed_parent=int((ix!=ixh).sum()),
            release=float(np.maximum(-motion,0).sum()),restore=float(np.maximum(motion,0).sum()),
            robust=float(y[4]),objective=float(utility(y)),relative_l2=(travel/baseline)**.5)
        return v,rec,measured

    selected={}
    metadata={}
    predicted_gain=0.
    def keep(k,index,v,r,point,radius):
        selected[k]=(index,v,dict(r))
        metadata[k]=dict(stats=point,radius=radius,changed=int((index!=ixh).sum()),
                         relative_l2=norm(v-weights[H])/(baseline**.5 or 1.))
    keep("predicted",ixh,weights[H],parent,center,0.)
    screens=settings.get("screen",{"net":"protected"} if "protected" in cfg["arms"] else {})
    joint=settings.get("joint",{})
    checked={v:k for k,v in screens.items()}
    for name in checked:
        keep(name,ixh,weights[H],parent,center,0.)
    for k in settings["terms"]:
        keep(k,ixh,weights[H],parent,center,0.)
        log=meta["trials"][k]=[]
        for radius in settings["radii"]:
            tick=now()
            if k in joint:
                ix,proof=t.common_search(unit,gains[joint[k]],gains["teacher_ce"],
                                         (mask,energy,dist),ixp,ixh,radius,cfg["solver"])
            else:
                ix,proof=search(unit,gains[k],(mask,energy,dist),ixp,ixh,radius,cfg["solver"])
            solve=now()-tick
            v,r,point=trial(ix,radius)
            eligible=point is not None and accept(point,center,k)
            if k in joint and eligible:
                eligible=point["teacher_ce"]<=center["teacher_ce"]
            log.append(dict(radius=radius,solve_seconds=solve,seconds=now()-tick,
                       proof=proof,feasible=point is not None,changed=int((ix!=ixh).sum()),
                       accepted=eligible,stats=point))
            if point is None:
                continue
            if k=="boundary" and proof["predicted"]>predicted_gain:
                keep("predicted",ix,v,r,point,radius)
                predicted_gain=proof["predicted"]
            best=metadata[k]["stats"]
            if eligible and order(point,k,r["objective"])<order(best,k,selected[k][2]["objective"]):
                keep(k,ix,v,r,point,radius)
            if k in screens and eligible and point["teacher_ce"]<=center["teacher_ce"]:
                screen=screens[k]
                best=metadata[screen]["stats"]
                if order(point,k,r["objective"])<order(best,k,selected[screen][2]["objective"]):
                    keep(screen,ix,v,r,point,radius)
    meta["seconds"]=now()-start
    meta["selected"]=metadata
    for name in cfg["arms"][cfg["source_arms"]:]:
        ix,v,rec=selected[name]
        assert rec["written"]["teacher"]>=ref["written"]["teacher"]
        assert rec["written"]["repair"]>=ref["written"]["repair"]
        if name!="predicted":
            term=checked.get(name,name)
            assert accept(metadata[name]["stats"],center,term)
            if name in checked or name in joint:
                assert metadata[name]["stats"]["teacher_ce"]<=center["teacher_ce"]
        weights[name]=v
        chosen[name]=ix
        records[name]=rec
    write(t.matrices,w)


def select(t,mem,ids,old,new):
    width=pin_width(t,ids)
    choices,plan,inputs=previous["select"](t,mem,ids,old,new,polish=base["refine"],extend=extend)
    plan["common_width"]=width
    return choices,plan,inputs


def run(i,cfg):
    return shared["run"](i,cfg,select=select,audit=held)


if __name__=="__main__":
    source["execute"](run)
