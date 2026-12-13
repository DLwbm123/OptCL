"""Deployable rotations are finalized before any cross-fitted offline diagnostic."""
from pathlib import Path
import runpy
import math
import numpy as np
import torch
from torch.nn import functional as F

from balance import choices,root,Budget

oldrun = runpy.run_path(str(root/"transfer_pressure_v150/train.py"))
from step import source, write, flat, dot, norm, now
from scoring import observe, compare, measuring


def directions(t,ids):
    """Teacher and label directions on exactly the same inputs, never an update to training."""
    old = oldrun["columns"](t)
    a,b = ([torch.zeros_like(p) for p in t.matrices] for _ in range(2))
    with measuring(t):
        for x,y in oldrun["examples"](t,ids):
            q = t.teacher(x,y).float().index_select(1,old)
            assert (q.sum(1)>0).all()
            z,labels = t.predict(x,y)
            z = z.float()
            ce = F.cross_entropy(z,labels,reduction="sum")
            distill = -(q/q.sum(1,keepdim=True)*z.log_softmax(1).index_select(1,old)).sum()
            for j,(dst,loss) in enumerate(((a,distill),(b,ce))):
                gs = torch.autograd.grad(loss/len(ids),t.matrices,retain_graph=j==0)
                for p,v in zip(dst,gs):
                    p.add_(v)
    return flat(a),flat(b)


def groups(t):
    """Disjoint class-balanced diagnostic folds. Never called until the real actions are locked."""
    if t.text:
        ids = t.task.valid[0]
        by = ids.reshape(15,20)
        assert (t.task.labels[by]==t.task.classes[0][:,None]).all()
        count,half = 8,10
    else:
        ids = t.task.seq.valid[0]
        labels = t.task.seq.lut[t.task.seq.train.y[ids]]
        by = torch.stack([ids[labels==i] for i in range(10)])
        assert tuple(by.shape)==(10,50)
        count,half = 15,25
    score = [by[:,j*half:(j+1)*half].T.flatten() for j in range(2)]
    assert set(score[0].tolist()).isdisjoint(score[1].tolist())
    assert set(score[0].tolist())|set(score[1].tolist())==set(ids.tolist())
    data = []
    for j,held in enumerate(score):
        start = (1-j)*half
        support = by[:,start:start+count].T.flatten()
        assert len(support)==len(t.check)//2
        assert set(support.tolist()).isdisjoint(held.tolist())
        data.append((support,held))
    return data


def cosine(a,b):
    return dot(a,b)/max(norm(a)*norm(b),1.e-30)


class Point:
    def __init__(self,t):
        self.t = t
        self.w = flat(t.matrices)
        self.d = self.w-t.anchor[t.mask]
        self.theta = t.cfg["angle"]
        self.right = t.steps%2==0
        self.teacher,self.guard = oldrun["signals"](t)
        self.a,self.b = directions(t,t.check[:len(t.check)//2])
        assert torch.equal(flat(t.matrices),self.w)

    def build(self,a,names):
        t = self.t
        ax,x,stats = choices(t.matrices,self.d,self.guard,a,self.b,self.theta,self.right)
        wts,records = {},{}
        if "raw" in names:
            legacy = Budget(t.matrices,self.d,self.theta,self.right,self.teacher,self.guard,self.b)
            x["raw"] = legacy.choose("raw")[0]
        for name in names:
            param = self.w+ax.change(x[name]).float()
            step = param-self.w
            assert torch.isfinite(param).all()
            g = dot(self.guard,step)
            lhs,rhs = -dot(a,step),-dot(self.b,step)
            valid = g<=0.
            if name=="maximin":
                valid = valid and min(lhs,rhs)>=0.
            if name=="raw":
                valid = valid and dot(self.teacher,step)<=0.
            wts[name] = param if valid else self.w
            p,q = stats["capacity_old"],stats["capacity_new"]
            records[name] = dict(accepted=valid,active=int((x[name]!=0).sum()),
                proposed=norm(x[name]),actual=norm(step),native=g,linear_old=lhs,linear_new=rhs,
                fraction_old=lhs/p if p else None,fraction_new=rhs/q if q else None,
                norm_error=abs(norm(self.d.double()+step)-norm(self.d))/norm(self.d))
            assert records[name]["norm_error"]<1.e-5
        stats.update(records=records,cos_new=cosine(a,self.b),cos_proxy=cosine(a,self.a))
        return wts,stats

    def freeze(self):
        wts,info = self.build(self.a,self.t.cfg["arms"][1:])
        assert torch.equal(self.w,flat(self.t.matrices))
        return {"base":self.w,**wts},info


def evaluate(t,weights,old):
    ref = None
    scores = {}
    new = (t.task.valid if t.text else t.task.seq.valid)[1]
    check = t.check[len(t.check)//2:]
    for arm,w in weights.items():
        write(t.matrices,w)
        obs = dict(old=observe(t,old,0,True),new=observe(t,new,1,True),
                   check=observe(t,check,1,False))
        if ref is None:
            ref = obs
        scores[arm] = {k:compare(v,ref[k]) for k,v in obs.items()}
    return scores


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    t = source["Task"](i,cfg)
    t.start()
    print("ready",i,flush=True)
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    else:
        entry = {id(p):w.view_as(p) for p,w in zip(t.ps,t.anchor.split([v.numel() for v in t.ps]))}
        assert all(torch.equal(p[:10],entry[id(p)][:10]) for p in t.model.fc.parameters())
    assert set(t.fit.tolist()).isdisjoint(t.check.tolist())
    del t.opt
    first = now()
    point = Point(t)
    fixed,plan = point.freeze()
    assert list(fixed)==cfg["arms"]
    stamp = {k:w._version for k,w in fixed.items()}
    isolated = now()
    print("locked",i,flush=True)
    # Offline only. Parameters below never enter the deployable set or resume training.
    folds = []
    for k,(support,held) in enumerate(groups(t)):
        assert torch.equal(flat(t.matrices),point.w)
        teacher,label = directions(t,support)
        info,control = {},{}
        for kind,v in (("soft",teacher),("label",label)):
            active,info[kind] = point.build(v,["fixed","maximin"])
            control.update({kind+"_"+s:w for s,w in active.items()})
        assert list(control)==cfg["audit"]
        try:
            scores = evaluate(t,{**fixed,**control},held)
        finally:
            write(t.matrices,point.w)
        assert all(w._version==stamp[a] for a,w in fixed.items())
        folds.append(dict(k=k,n_source=len(support),n_held=len(held),
            teacher_label=cosine(teacher,label),arms=scores,offline=info))
        print("fold",i,k,flush=True)
    assert torch.equal(flat(t.matrices),point.w)
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",initial=t.initial,
                steps=t.steps,plan=plan,folds=folds,seconds=now()-start,
                choose_seconds=isolated-first,offline_seconds=now()-isolated,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
