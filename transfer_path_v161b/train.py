"""Steer only the generators accepted on the same v160e trajectory."""
from pathlib import Path
import runpy
import sys
import torch
from torch.nn import functional as F

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_reserve_v161"))
v1=runpy.run_path(str(root/"transfer_reserve_v161"/"train.py"))
sys.path.insert(0,str(root/"transfer_stable_v160c"))
repeat=runpy.run_path(str(root/"transfer_stable_v160c"/"train.py"))
study=v1["study"]
source=v1["source"]
J=study["J"]
from curve import Curve
import memory,orbit
from scoring import batches,measuring
from step import norm,write


@torch.no_grad()
def observe(t,ids,q):
    old,prob=q
    n=right=0
    ce=target=0.
    with measuring(t):
        for z,y in batches(t,ids):
            z=z.float()
            assert torch.isfinite(z).all()
            total=len(y)
            right+=int((z.argmax(1)==y).sum())
            ce+=float(F.cross_entropy(z,y,reduction="sum"))
            lp=z.log_softmax(1).index_select(1,old)
            target+=float(-(prob[n:n+total]*lp).sum())
            n+=total
    assert n==len(ids)
    return dict(n=n,ce=ce/n,correct=right,teacher=target/n)


def reference(t,sketch,fixed,ids,old,new,cfg):
    captured=[]
    def remember(name,step,k,proof,meta,terms):
        if name=="plain":
            assert step==len(captured)
            captured.append(k.detach())
        return k,proof,meta
    args=dict(cfg,goals={key:cfg["goals"][key] for key in ("plain","two")})
    book=repeat["choose"](t,sketch,fixed,ids,old,new,args,policy=remember)
    history=book["steps"]["plain"]["history"]
    assert len(captured)==len(history)
    steps=[(k,x["degrees"]) for k,h in zip(captured,history) for x in h["trials"] if x["accepted"]]
    assert sum(a for _,a in steps)==book["steps"]["plain"]["degrees"]
    return book,steps


def solve_path(t,sketch,fixed,ids,old,new,cfg,book,steps,f,f0):
    entry=t.anchor[t.mask]
    start=fixed[J]
    drift=start-entry
    final=fixed["plain"]
    q=study["prepare"](t,ids,old,study["shared"]["oldrun"]["examples"],measuring)
    write(t.matrices,final)
    reference=observe(t,ids,q)
    base=book["steps"]["plain"]
    original=base["trials"][0] if steps else book["start"]
    assert reference["correct"]==original["correct"] and abs(reference["ce"]-original["ce"])<1.e-7
    book["final"]=reference
    book["arcs"]={}
    if not steps:
        for name in cfg["plans"]:
            if cfg["plans"][name]!="reference":
                book["steps"][name]=base
                book["arcs"][name]=dict(tilt=0.,reason="no_path",attempts=[],moves=0,edit=0.)
                fixed[name]=final
        return
    layer=memory.readout(t)
    risk=memory.Risk(sketch,layer,old,new,drift)
    baseline=book["proxy"]["pressure"]
    last_value=base["trials"][0]["change"]["pressure"]
    chart=Curve(t.matrices,entry,start,steps,cfg["block"])
    assert torch.equal(chart.end.detach(),final)
    _,g=study["panel"](t,ids,new,q)
    costs={key:chart.pullback(v) for key,v in g.items()}
    del g
    local=memory.Risk(sketch,layer,old,new,final-entry)
    costs["pressure"]=chart.pullback(local.gradient("pressure")[0])
    views={"none":{}}
    for plan,ref in (("ce",None),("fit",f0)):
        if plan in cfg["plans"].values():
            views[plan]=v1["probe"](t,f,new,ref,chart)
    del chart.end
    cache={}

    @torch.no_grad()
    def evaluate(d,phi):
        prev=0.
        path=[]
        for w,deg,orth,block_error in chart.path(d,phi):
            actual=w-start
            norm_error=abs(norm((drift+actual).double())/norm(drift.double())-1.)
            assert torch.isfinite(w).all() and norm_error<1.e-5
            value=float(risk.value("pressure",sketch.action(actual)))-baseline
            write(t.matrices,w)
            point=observe(t,ids,q)
            ok=(point["correct"]>=book["start"]["correct"]-cfg["allow_miss"] and
                point["ce"]<=book["start"]["ce"]+cfg["delta_ce"] and value<=prev)
            path.append(dict(degrees=deg,accepted=ok,orth=orth,norm_error=norm_error,block_error=block_error,
                              change={"pressure":value},relative=norm(actual)/norm(drift),**point))
            if not ok:
                return None,path
            prev=value
        return w,path

    for name in sorted(cfg["plans"],key=lambda x:x=="no_final"):
        mode=cfg["plans"][name]
        if mode=="reference":
            continue
        if name=="no_final":
            direction,proof=cache["route"]
        else:
            terms={**costs,**views[mode]}
            terms={k:terms[k] for k in cfg["goals"][name]}
            if name=="tail":
                terms={k:torch.cat((torch.zeros_like(v[:-chart.n]),v[-chart.n:])) for k,v in terms.items()}
            direction,proof=orbit.common(terms)
            if name=="route":
                cache["route"]=(direction,proof)
        fixed[name]=final
        selected=0.
        attempts=[]
        trial=base["trials"][0]
        reason="flat" if proof["lower"]<=0 else "rejected"
        if proof["lower"]>0.:
            for phi in cfg["tilts"]:
                w,path=evaluate(direction,phi)
                prefix=w is not None
                old_ok=(prefix and path[-1]["change"]["pressure"]<=last_value)
                teacher_ok=(prefix and path[-1]["teacher"]<=reference["teacher"])
                ok=prefix and ((old_ok and teacher_ok) or name=="no_final")
                attempts.append(dict(tilt=phi,path=path,prefix=prefix,old_ok=old_ok,teacher_ok=teacher_ok,
                                     accepted=ok))
                if ok:
                    selected=phi
                    reason="accepted"
                    fixed[name]=w
                    trial=dict(path[-1],degrees=base["degrees"],orth=max(z["orth"] for z in path),
                               norm_error=max(z["norm_error"] for z in path))
                    break
        book["steps"][name]=dict(degrees=base["degrees"],proof=proof,trials=[trial])
        book["arcs"][name]=dict(tilt=selected,reason=reason,moves=len(steps),attempts=attempts,
                                  edit=norm(fixed[name]-final)/norm(drift))


def choose(t,sketch,fixed,ids,old,new,cfg):
    book,steps=reference(t,sketch,fixed,ids,old,new,cfg)
    f=v1["fit_ids"](t,ids,new)
    write(t.matrices,fixed["base"])
    f0,book["adam_fit"]=v1["scores"](t,f,new)
    _,book["adam_a"]=v1["scores"](t,ids,new)
    solve_path(t,sketch,fixed,ids,old,new,cfg,book,steps,f,f0)
    book["fit"]={}
    for name,w in fixed.items():
        write(t.matrices,w)
        _,book["fit"][name]=v1["scores"](t,f,new)
    write(t.matrices,fixed["base"])
    return book


def run(i,cfg):
    return study["run"](i,cfg,selector=choose)


if __name__=="__main__":
    source["execute"](run)
