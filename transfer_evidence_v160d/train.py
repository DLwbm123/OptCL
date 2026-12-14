"""Separate conditional teacher and total old group evidence on current samples."""
from pathlib import Path
import sys
import runpy
import torch
from signals import parts,combine

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_competition_v160"))
study=runpy.run_path(str(root/"transfer_competition_v160"/"train.py"))
source=study["source"]
from step import flat,norm,write
from scoring import batches,measuring
import memory
import orbit

J=study["J"]


def measure(t,ids,q):
    old,probs=q
    data=study["origin"]["blank"](t)
    index=0
    err=0.
    values=[]
    with measuring(t):
        for z,y in batches(t,ids):
            full,conditional,mass=parts(z.float(),old,probs[index:index+len(y)])
            err=max(err,float((full-conditional-mass).detach().abs().max()))
            values.append(torch.stack([full.detach(),conditional.detach(),mass.detach()],1))
            study["origin"]["accumulate"](data,conditional.sum()/len(ids),t.matrices)
            index+=len(y)
    assert err<1.e-4 and index==len(ids)
    means=torch.cat(values).double().mean(0).tolist()
    return flat(data),dict(full=means[0],conditional=means[1],mass=means[2],split_error=err)


def choose(t,sketch,fixed,ids,old,new,cfg):
    j=fixed[J]
    drift=j-t.anchor[t.mask]
    space=orbit.Orbit(t.matrices,drift,cfg["block"])
    risk=memory.Risk(sketch,memory.readout(t),old,new,drift)
    gradient,baseline=risk.gradient("pressure")
    penalty=space.pullback(gradient)
    del gradient
    xs={"A":ids,"F":t.matched[:len(ids)]}
    fids=set(xs["F"].tolist())
    assert len(fids)==len(ids) and fids<=set(t.fit.tolist()) and fids.isdisjoint(t.check.tolist())
    panels={}
    views={}
    for key,rows in xs.items():
        if t.text:
            labels=t.task.targets[torch.as_tensor(rows,device=old.device)]
        else:
            labels=t.task.seq.lut[t.task.seq.train.y[rows]]
        assert torch.equal(torch.unique(labels).sort().values,new)
        assert (labels[:,None]==new[None,:]).sum(0).eq(len(ids)//len(new)).all()
        q=study["prepare"](t,rows,old,study["shared"]["oldrun"]["examples"],measuring)
        write(t.matrices,j)
        stats,g=study["panel"](t,rows,new,q)
        cond,report=measure(t,rows,q)
        panels[key]=dict(**stats,**report)
        v={k:space.pullback(x) for k,x in g.items()}
        v["conditional"]=space.pullback(cond)
        v["mass"]=v["teacher"]-v["conditional"]
        views[key]=v
        panels[key].update(norm_cond=norm(v["conditional"]),norm_mass=norm(v["mass"]),
            norm_teacher=norm(v["teacher"]))
        del g,cond,q
    center=panels["A"]
    stamps=dict(start=center,panels=panels,steps={},proxy={"pressure":baseline},
                shift_ratio=norm(risk.center)/max(norm(sketch.means),1.e-20))
    for name,selection in cfg["sources"].items():
        pool=combine(views,selection)
        pool["pressure"]=penalty
        k,proof=orbit.common({term:pool[term] for term in cfg["goals"][name]})
        fixed[name]=j
        selected=0.
        trials=[]
        if proof["lower"]>0.:
            for deg in cfg["angles"]:
                move,orth=space.change(k,deg)
                w=j+move.float()
                actual=w-j
                err=abs(norm((drift+actual).double())/norm(drift.double())-1.)
                assert torch.isfinite(w).all() and err<1.e-5
                change=float(risk.value("pressure",sketch.action(actual)))-baseline
                write(t.matrices,w)
                scores,_=study["panel"](t,ids,new)
                ok=(change<=0 and scores["ce"]<=center["ce"]+cfg["delta_ce"]
                    and scores["correct"]>=center["correct"]-cfg["allow_miss"])
                trials.append(dict(degrees=deg,accepted=ok,relative=norm(actual)/norm(drift),orth=orth,
                    norm_error=err,change={"pressure":change},**scores))
                if ok:
                    selected=deg
                    fixed[name]=w
                    break
        stamps["steps"][name]=dict(degrees=selected,proof=proof,trials=trials)
    write(t.matrices,fixed["base"])
    return stamps


def run(i,cfg):
    return study["run"](i,cfg,selector=choose)


if __name__=="__main__":
    source["execute"](run)
