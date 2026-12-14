"""The v160 trajectory with coupled block radii and cumulative relinearization."""
from pathlib import Path
import runpy
import sys
import torch
from trust import solve

root=Path(__file__).resolve().parents[1]
base=root/"transfer_competition_v160"
sys.path.insert(0,str(base))
study=runpy.run_path(str(base/"train.py"))
source=study["source"]
from step import write,norm
from calibrate import halves
import memory
import orbit

J=study["J"]
panel=study["panel"]


def choose(t,sketch,fixed,ids,old,new,cfg,policy=None):
    start=fixed[J]
    entry=t.anchor[t.mask]
    d0=start-entry
    layer=memory.readout(t)
    risk=memory.Risk(sketch,layer,old,new,d0)
    panels=(ids,*halves(ids,len(new)))
    targets=[study["prepare"](t,p,old,study["shared"]["oldrun"]["examples"],study["measuring"])
             for p in panels]
    zero=torch.zeros_like(risk.center)
    baseline=float(risk.value("pressure",zero))

    def local(current):
        write(t.matrices,current)
        space=orbit.Orbit(t.matrices,current-entry,cfg["block"])
        views=[]
        for j,(p,q) in enumerate(zip(panels,targets)):
            point,grads=panel(t,p,new,q)
            if j==0:
                start_stats=point
            views.append({key:space.pullback(v) for key,v in grads.items()})
            del grads
        at=memory.Risk(sketch,layer,old,new,current-entry)
        views[0]["pressure"]=space.pullback(at.gradient("pressure")[0])
        return start_stats,space,views[0],views[1:]

    reference,initial,costs,parts=local(start)
    stamps=dict(start=reference,proxy=dict(pressure=baseline),steps={},
                shift_ratio=norm(risk.center)/max(norm(sketch.means),1.e-20))
    for name,terms in cfg["goals"].items():
        original=name in ("plain","bridge")
        mode="plain" if original else name
        mode=cfg.get("block_modes",{}).get(name,mode)
        total=0.
        limit=1 if name in ("bridge","one") else cfg["max_updates"]
        limit=min(limit,cfg.get("updates",{}).get(name,limit))
        history=[]
        incumbent=start
        last=baseline
        selected=None
        max_orth=max_err=0.
        for step in range(limit):
            angles=[deg for deg in cfg["angles"] if deg+total<=cfg["cap_degrees"]]
            if not angles:
                break
            if step:
                _,space,terms_at,sub=local(incumbent)
            else:
                space,terms_at,sub=initial,costs,parts
            k,proof,stats=solve(terms_at,sub,terms,space.counts,mode,
                                cfg["shuffle"]+t.seed,orbit.common)
            if policy is not None:
                k,proof,stats=policy(name,step,k,proof,stats,terms_at)
            record=dict(proof=proof,block=stats,trials=[])
            history.append(record)
            moved=False
            if proof["lower"]>0.:
                for deg in angles:
                    motion,orth=space.change(k,deg)
                    candidate=incumbent+motion.float()
                    actual=candidate-start
                    err=abs(norm((d0+actual).double())/norm(d0.double())-1.)
                    assert torch.isfinite(actual).all() and err<1.e-5
                    max_orth=max(max_orth,orth)
                    max_err=max(max_err,err)
                    value=float(risk.value("pressure",sketch.action(actual)))
                    write(t.matrices,candidate)
                    point,_=panel(t,ids,new)
                    ok=(point["correct"]>=reference["correct"]-cfg["allow_miss"] and
                        point["ce"]<=reference["ce"]+cfg["delta_ce"] and
                        ("pressure" not in terms or value<=last))
                    trial=dict(accepted=ok,degrees=deg,orth=orth,norm_error=err,change={"pressure":value-baseline},
                               relative=norm(actual)/norm(d0),**point)
                    record["trials"].append(trial)
                    if ok:
                        last=value
                        incumbent=candidate
                        total+=deg
                        moved=True
                        selected=trial
                        break
            del space,terms_at,sub
            if not moved:
                break
        assert total<=cfg["cap_degrees"]
        trials=[] if selected is None else [dict(selected,degrees=total,orth=max_orth,norm_error=max_err)]
        fixed[name]=incumbent
        stamps["steps"][name]=dict(degrees=total,proof=history[0]["proof"],trials=trials,history=history)
    write(t.matrices,fixed["base"])
    return stamps


def run(i,cfg):
    return study["run"](i,cfg,selector=choose)


if __name__=="__main__":
    source["execute"](run)
