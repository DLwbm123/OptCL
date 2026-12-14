"""Reverse sweep over fixed rotations. All choices are sealed before the independent readout."""
from pathlib import Path
import math
import runpy
import sys
import torch
from alloc import restricted,coefficients,OLD,NEW

root=Path(__file__).resolve().parents[1]
prior_dir=root/"transfer_path_v161b"
sys.path.insert(0,str(prior_dir))
prior=runpy.run_path(str(prior_dir/"train.py"))
v1=prior["v1"]
study=prior["study"]
source=prior["source"]
J=study["J"]
from curve import Curve,apply as move
import orbit
import memory
from scoring import measuring
from step import write,norm


def selection(t,sketch,fixed,ids,old,new,cfg):
    book,steps=prior["reference"](t,sketch,fixed,ids,old,new,cfg)
    f=v1["fit_ids"](t,ids,new)
    write(t.matrices,fixed["base"])
    f0,book["adam_fit"]=v1["scores"](t,f,new)
    _,book["adam_a"]=v1["scores"](t,ids,new)
    inherited={key:cfg["plans"][key] for key in ("plain","two","relative")}
    prior["solve_path"](t,sketch,fixed,ids,old,new,dict(cfg,plans=inherited),book,steps,f,f0)
    base=book["steps"]["plain"]
    book["sweeps"]={}
    extra=[key for key in cfg["plans"] if key not in inherited]
    if steps:
        sweep(t,sketch,fixed,ids,old,new,cfg,book,steps,f,f0,extra)
    else:
        for name in extra:
            book["sweeps"][name]=dict(history=[],edit=0.,teacher=0.,pressure=0.)
            book["steps"][name]=base
            fixed[name]=fixed["plain"]
    book["fit"]={}
    for name,w in fixed.items():
        write(t.matrices,w)
        _,book["fit"][name]=v1["scores"](t,f,new)
    write(t.matrices,fixed["base"])
    return book


def sweep(t,sketch,fixed,ids,old,new,cfg,book,steps,f,f0,extra):
    start=fixed[J]
    entry=t.anchor[t.mask]
    final=fixed["plain"]
    drift=start-entry
    base=book["steps"]["plain"]
    reference=base["trials"][0]
    heads=[v for h in base["history"] for v in h["trials"] if v["accepted"]]
    assert len(steps)==len(heads) and sum(v["degrees"] for v in heads)==base["degrees"]
    original=dict(pressure=reference["change"]["pressure"],teacher=book["final"]["teacher"])
    q=study["prepare"](t,ids,old,study["shared"]["oldrun"]["examples"],measuring)
    layer=memory.readout(t)
    risk=memory.Risk(sketch,layer,old,new,drift)
    baseline=book["proxy"]["pressure"]
    begin=book["start"]
    denominator=norm(drift)
    length=norm(drift.double())
    assert denominator>0 and length>0

    def linearize(chart,current,slot):
        assert torch.equal(chart.end.detach(),current)
        write(t.matrices,current)
        _,g=study["panel"](t,ids,new,q)
        def select(z):
            return z[slot*chart.n:(slot+1)*chart.n].clone()
        terms={k:select(chart.pullback(v)) for k,v in g.items()}
        del g
        local=memory.Risk(sketch,layer,old,new,current-entry)
        terms["pressure"]=select(chart.pullback(local.gradient("pressure")[0]))
        terms.update({k:select(v) for k,v in v1["probe"](t,f,new,f0,chart).items()})
        del chart.end
        assert set(terms)==set(NEW+OLD)
        return terms

    @torch.no_grad()
    def evaluate(chart,sequence,slot,vec,tilt,share):
        direction=torch.zeros_like(chart.base)
        direction[slot*chart.n:(slot+1)*chart.n]=vec
        keys,error=chart.move(direction,tilt)
        assert all(torch.equal(k,old_key) for i,(k,(old_key,_)) in enumerate(zip(keys,sequence)) if i!=slot)
        # Only the unmodified prefix can be reused during a reverse sweep.
        prev=heads[slot-1]["change"]["pressure"] if slot else 0.
        trace=[]
        w=start
        for i,(k,deg) in enumerate(zip(keys,chart.angles)):
            w,orth=move(chart.params,entry,w,k,deg,chart.block)
            if i<slot:
                assert torch.equal(k,steps[i][0])
                continue
            delta=w-start
            err=abs(norm((drift+delta).double())/length-1.)
            assert torch.isfinite(w).all() and err<1.e-5
            proxy=float(risk.value("pressure",sketch.action(delta)))-baseline
            write(t.matrices,w)
            pt=prior["observe"](t,ids,q)
            ok=(pt["correct"]>=begin["correct"]-cfg["allow_miss"] and
                pt["ce"]<=begin["ce"]+cfg["delta_ce"] and proxy<=prev)
            trace.append(dict(position=i+1,degrees=deg,accepted=ok,orth=orth,norm_error=err,
                             change={"pressure":proxy},relative=norm(delta)/denominator,**pt))
            if not ok:
                break
            prev=proxy
        passed=all(v["accepted"] for v in trace) and len(trace)==len(sequence)-slot
        safe=passed and proxy<=original["pressure"] and pt["teacher"]<=original["teacher"]
        log=dict(tilt=tilt,share=share,path=trace,block_error=error,prefix=passed,accepted=safe)
        if not safe:
            return None,log
        # A clone avoids retaining concatenated buffers for all preceding steps.
        new_steps=list(sequence)
        new_steps[slot]=(keys[slot].clone(),sequence[slot][1])
        point=dict(trace[-1],degrees=base["degrees"],orth=max(v["orth"] for v in trace),
                   norm_error=max(v["norm_error"] for v in trace))
        return (new_steps,w,point),log

    def optimize(current,slot,reallocate,spend,known=None):
        seq,w,pt=current
        actual=dict(pressure=pt["change"]["pressure"],teacher=pt["teacher"])
        slack={s:original[s]-actual[s] for s in OLD}
        assert min(slack.values())>=0.
        chart=Curve(t.matrices,entry,start,seq,cfg["block"])
        terms=linearize(chart,w,slot) if known is None else known
        if known is not None:
            assert torch.equal(chart.end.detach(),w)
            del chart.end
        joint,proof=orbit.common({s:terms[s] for s in cfg["goals"]["budget"]})
        log=dict(position=slot+1,slack=slack,proof=proof,proposals=[],alternatives=[],tilt=0.,share=0.,
                 solution=dict(status="none"),predicted=0.)
        if proof["lower"]<=0.:
            return current,log
        for tilt in cfg["tilts"]:
            found,row=evaluate(chart,seq,slot,joint,tilt,0.)
            log["proposals"].append(row)
            if found is not None:
                break
        if found is None:
            return current,log
        log["tilt"]=tilt
        log["predicted"]=min(proof["derivative"][s] for s in NEW)
        if not reallocate:
            return found,log
        reserve={s:slack[s] if spend else 0. for s in OLD}
        free,solution=restricted(terms,math.radians(tilt),reserve,log["predicted"],cfg)
        log["solution"]=solution
        if free is None:
            return found,log
        for share in cfg["blend"]:
            candidate,row=evaluate(chart,seq,slot,joint*(1.-share)+free*share,tilt,share)
            log["alternatives"].append(row)
            if candidate is not None:
                log.update(share=share,predicted=coefficients(proof,solution,share))
                return candidate,log
        return found,log

    initial=(steps,final,dict(reference,teacher=original["teacher"]))
    end=len(steps)-1
    initial_terms=linearize(Curve(t.matrices,entry,start,steps,cfg["block"]),final,end)
    tails={}
    for alter in (False,True):
        tails[alter]=optimize(initial,end,alter,False,initial_terms)
    del initial_terms
    for name in extra:
        mode=cfg["plans"][name]
        assert mode in ("last","last_free","joint","fixed","budget")
        alter=mode in ("last_free","fixed","budget")
        current,first=tails[alter]
        trace=[first]
        if mode not in ("last","last_free"):
            for slot in reversed(range(end)):
                current,log=optimize(current,slot,alter,mode=="budget")
                trace.append(log)
        seq,w,pt=current
        assert [angle for _,angle in seq]==[angle for _,angle in steps]
        fixed[name]=w
        book["sweeps"][name]=dict(history=trace,edit=norm(w-final)/denominator,
            pressure=pt["change"]["pressure"]-original["pressure"],teacher=pt["teacher"]-original["teacher"])
        book["steps"][name]=dict(degrees=base["degrees"],trials=[pt],proof=first["proof"])


def run(i,cfg):
    return study["run"](i,cfg,selector=selection)


if __name__=="__main__":
    source["execute"](run)
