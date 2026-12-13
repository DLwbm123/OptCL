"""Paired endpoint study. The fitted intercept cannot reach any model readout."""
from pathlib import Path
import json
import runpy
import sys
import torch

from criterion import gap,intercept,terms

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_ranking_v152"))
audit = runpy.run_path(str(root/"transfer_ranking_v152/train.py"))
prior = audit["prior"]
oldcfg = json.loads((audit["previous"]/"lock.json").read_text())
from step import source, now, flat, write, dot, norm
from scoring import readout, measuring, batches
from ranking import shifts, separation
from budget import Budget


def targets(t,ids):
    ref = prior["ref"]
    old = ref["columns"](t)
    with torch.no_grad(),measuring(t):
        g0 = torch.cat([gap(z.float(),old) for z,_ in batches(t,ids)])
        offset,err = intercept(g0.double().cpu().numpy())
        assert err<t.cfg["root_tolerance"]
    result = {}
    check = []
    with measuring(t):
        for x,y in ref["examples"](t,ids):
            q = t.teacher(x,y).index_select(1,old).float()
            assert (q.sum(1)>0).all()
            raw,labels = t.predict(x,y)
            assert not torch.isin(labels,old).any()
            z = raw.float()
            check.append(gap(z.detach(),old))
            losses = terms(z,labels,q/q.sum(1,keepdim=True),old,offset)
            for i,(key,loss) in enumerate(losses.items()):
                grads = torch.autograd.grad(loss.sum()/len(ids), t.matrices,retain_graph=i<len(losses)-1)
                if key not in result:
                    result[key] = flat(grads)
                else:
                    result[key].add_(flat(grads))
    assert torch.equal(g0,torch.cat(check))
    result["fixed"] = .5*(result["teacher"]+result["current"])
    assert all(torch.isfinite(v).all() for v in result.values())
    return result, dict(intercept=offset,root_error=err,
        at_zero=float(g0.sigmoid().mean()),at_root=float((g0+offset).sigmoid().mean()))


def generate(t,ids,cfg):
    start = now()
    old_plan = prior["Endpoint"](t,ids)
    grad = old_plan.targets[1]
    previous, _ = old_plan.decide()
    weights = {arm:previous[arm] for arm in ("base","raw","mean","joint")}
    w,d = old_plan.w,old_plan.d
    del old_plan, previous
    ready = now()
    scores,details = targets(t,ids)
    checkpoint = now()
    coords = {}
    report = {}
    for arm,v in scores.items():
        selector = Budget(t.matrices,d,cfg["angle"],t.steps%2==0,v,grad,torch.zeros_like(v))
        coords[arm],_ = selector.choose("raw")
        axes = selector.axes
        del selector
    shared = min(norm(coords[a]) for a in ("fixed","inside","profile"))
    assert shared>0
    for a in ("fixed","inside","profile"):
        coords["eq_"+a] = coords[a]*(shared/norm(coords[a]))
    for arm,x in coords.items():
        v = scores[arm.removeprefix("eq_")]
        proposed = w+axes.change(x).float()
        delta = proposed-w
        a,g = dot(v,delta), dot(grad,delta)
        assert torch.isfinite(proposed).all()
        accepted = arm.startswith("eq_") or (a<=0 and g<=0)
        weights[arm] = proposed if accepted else w
        report[arm] = dict(accepted=accepted,target=norm(x),length=norm(delta),active=int((x!=0).sum()),
            angle_right=axes.right,native=g,objective=a,within_mixture=dot(scores["inside"],delta),
            norm_error=abs(norm(d.double()+delta)-norm(d))/norm(d))
        assert report[arm]["norm_error"]<1.e-5
    assert torch.equal(flat(t.matrices),w)
    assert set(cfg["arms"])==set(weights)
    details.update(actions=report,common=shared,reference_seconds=ready-start,signal_seconds=checkpoint-ready,
                   all_seconds=now()-start)
    return weights,details


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    # The imported control builder checks its own arm names. It uses the new seeds throughout.
    assert all(cfg[k]==oldcfg[k] for k in ("hold_per_class","steps","cut","angle","keep","cuts","feasibility"))
    t = source["Task"](i,{**cfg,"arms":oldcfg["arms"]})
    t.start()
    print("ready",i,flush=True)
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    else:
        orig = {id(p):w.view_as(p) for p,w in zip(t.ps,t.anchor.split([v.numel() for v in t.ps]))}
        assert all(torch.equal(p[:10],orig[id(p)][:10]) for p in t.model.fc.parameters())
    del t.opt
    parts = t.check[:len(t.check)//2],t.check[len(t.check)//2:]
    assert set(t.fit.tolist()).isdisjoint(t.check.tolist())
    assert set(parts[0].tolist()).isdisjoint(parts[1].tolist())
    weights,details = generate(t,parts[0],cfg)
    risk,offsets = {},{}
    for arm in cfg["arms"]:
        write(t.matrices,weights[arm])
        risk[arm] = audit["read"](t,parts[0])
        offsets[arm] = float((risk[arm].gap-risk["base"].gap).mean())
    print("locked",i,flush=True)
    valid = t.task.valid if t.text else t.task.seq.valid
    scores = {}
    baseline,original = None,None
    for arm in cfg["arms"]:
        write(t.matrices,weights[arm])
        stats,current = readout(t,parts,baseline)
        if baseline is None:
            baseline = current
        obs = dict(old=audit["read"](t,valid[0],True,True),new=audit["read"](t,valid[1],True))
        if original is None:
            original = obs
        bias = offsets[arm]
        pairs = {k:shifts(obs[k],original[k],k=="old",bias) for k in ("old","new")}
        for key,m in pairs.items():
            assert all(m[k]==stats[key][k] for k in ("correct","won","lost","n"))
        ranks = separation(obs["old"],obs["new"],original["old"],original["new"])
        scores[arm] = dict(scores=stats,bias=bias,readouts=pairs,ranking=ranks)
    write(t.matrices,weights["base"])
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",initial=t.initial,
                arms=scores,plan=details,steps=t.steps,seconds=now()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
