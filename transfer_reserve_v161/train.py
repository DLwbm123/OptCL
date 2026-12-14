"""Paired plasticity recovery without an old-example buffer."""
import runpy
from pathlib import Path
import sys
import torch
from solver import odds,regret,select,CORE

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_competition_v160"))
study=runpy.run_path(str(root/"transfer_competition_v160"/"train.py"))
from scoring import batches,measuring
from step import write,flat,norm
import orbit
import memory

J=study["J"]
panel=study["panel"]
source=study["source"]


def fit_ids(t,ids,new):
    f=t.matched[:len(ids)]
    assert len(f)==len(ids)==len(set(f.tolist()))
    assert set(f.tolist())<=set(t.fit.tolist()) and set(f.tolist()).isdisjoint(t.check.tolist())
    if t.text:
        y=t.task.targets[torch.as_tensor(f,device=new.device)]
    else:
        y=t.task.seq.lut[t.task.seq.train.y[f]]
    assert (y[:,None]==new[None,:]).sum(0).eq(len(ids)//len(new)).all()
    return f


@torch.no_grad()
def scores(t,ids,new):
    values=[]
    total=0
    with measuring(t):
        for z,y in batches(t,ids):
            values.append(odds(z,y,new))
            total+=int((z.argmax(1)==y).sum())
    result=torch.cat(values)
    assert result.shape==(len(ids),2) and torch.isfinite(result).all()
    return result,dict(correct=total,n=len(ids),odds=result.double().mean(0).tolist())


def probe(t,ids,new,reference,space):
    dst=[study["origin"]["blank"](t) for _ in range(2)]
    j=0
    with measuring(t),torch.enable_grad():
        for z,y in batches(t,ids):
            ref=None if reference is None else reference[j:j+len(y)]
            loss=regret(z,y,new,ref).sum(0)/len(ids)
            for index in range(2):
                study["origin"]["accumulate"](dst[index],loss[index],t.matrices,index==0)
            j+=len(y)
    assert j==len(ids)
    return {n:space.pullback(flat(v)) for n,v in zip(("probe_in","probe_out"),dst)}


def choose(t,sketch,fixed,ids,old,new,cfg):
    start=fixed[J]
    entry=t.anchor[t.mask]
    d0=start-entry
    f=fit_ids(t,ids,new)
    write(t.matrices,fixed["base"])
    a0,apart=scores(t,ids,new)
    f0,fpart=scores(t,f,new)
    q=study["prepare"](t,ids,old,study["shared"]["oldrun"]["examples"],measuring)
    write(t.matrices,start)
    layer=memory.readout(t)
    risk=memory.Risk(sketch,layer,old,new,d0)
    baseline=float(risk.value("pressure",torch.zeros_like(risk.center)))
    panels={"fit":(f,f0),"ce":(f,None),"same":(ids,a0)}
    first_views={}

    def local(w):
        write(t.matrices,w)
        space=orbit.Orbit(t.matrices,w-entry,cfg["block"])
        point,g=panel(t,ids,new,q)
        costs={key:space.pullback(v) for key,v in g.items()}
        del g
        at=memory.Risk(sketch,layer,old,new,w-entry)
        costs["pressure"]=space.pullback(at.gradient("pressure")[0])
        pilot=orbit.common({k:costs[k] for k in CORE})
        return point,space,costs,pilot

    reference,initial,base_terms,baseline_solution=local(start)
    out=dict(start=reference,proxy=dict(pressure=baseline),steps={},
             shift_ratio=norm(risk.center)/max(norm(sketch.means),1.e-20),
             adam_a=apart,adam_fit=fpart,fit={})
    def optimize(name,plan):
        limit=cfg["updates"].get(name,cfg["max_updates"])
        current=start
        total=0.
        last=baseline
        accepted=None
        history=[]
        max_orth=max_err=0.
        for step in range(limit):
            angles=[a for a in cfg["angles"] if total+a<=cfg["cap_degrees"]]
            if not angles:
                break
            if step:
                _,space,costs,pilot=local(current)
            else:
                write(t.matrices,start)
                space,costs,pilot=initial,base_terms,baseline_solution
            terms=costs.copy()
            if plan!="none":
                if not step and plan in first_views:
                    view=first_views[plan]
                else:
                    rows,target=panels[plan]
                    view=probe(t,rows,new,target,space)
                    if not step:
                        first_views[plan]=view
                terms.update(view)
            subset={s:terms[s] for s in cfg["goals"][name]}
            k,proof,extra=select(subset,name,pilot,orbit.common,cfg)
            info=dict(proof=proof,certificate=extra,trials=[])
            history.append(info)
            moved=False
            if proof["lower"]>0.:
                for deg in angles:
                    change,orth=space.change(k,deg)
                    candidate=current+change.float()
                    actual=candidate-start
                    err=abs(norm((d0+actual).double())/norm(d0.double())-1.)
                    assert torch.isfinite(actual).all() and err<1.e-5
                    max_orth=max(max_orth,orth)
                    max_err=max(max_err,err)
                    value=float(risk.value("pressure",sketch.action(actual)))
                    write(t.matrices,candidate)
                    result,_=panel(t,ids,new)
                    ok=(result["correct"]>=reference["correct"]-cfg["allow_miss"]
                        and result["ce"]<=reference["ce"]+cfg["delta_ce"] and value<=last)
                    trial=dict(accepted=ok,degrees=deg,orth=orth,norm_error=err,relative=norm(actual)/norm(d0),
                               change={"pressure":value-baseline},**result)
                    info["trials"].append(trial)
                    if ok:
                        last=value
                        current=candidate
                        total+=deg
                        moved=True
                        accepted=trial
                        break
            del k,space,subset,pilot,terms,costs
            if not moved:
                break
        assert total<=cfg["cap_degrees"]
        fixed[name]=current
        trials=[] if accepted is None else [dict(accepted,degrees=total,orth=max_orth,norm_error=max_err)]
        out["steps"][name]=dict(degrees=total,proof=history[0]["proof"],trials=trials,history=history)

    for name,plan in cfg["plans"].items():
        optimize(name,plan)
    for name,w in fixed.items():
        write(t.matrices,w)
        _,out["fit"][name]=scores(t,f,new)
    write(t.matrices,fixed["base"])
    return out


def run(i,cfg):
    return study["run"](i,cfg,selector=choose)


if __name__=="__main__":
    source["execute"](run)
