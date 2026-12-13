"""Periodic matrix corrections around a task-boundary snapshot."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

root=Path.cwd().parent
sys.path[:0]=[str(root),str(root/"transfer_rotation_v135"),str(root/"transfer_guard_v136")]
from rotate import apply, pair_axis
from solve import slopes, choose
from response_optimizer.cifar import strict, now


def capture(params):
    return [p.detach().clone() for p in params]


@torch.no_grad()
def put(params,values):
    assert len(params)==len(values)
    for p,v in zip(params,values):
        p.copy_(v)


def directions(mats,gradients,seed,rate,random):
    gen=torch.Generator().manual_seed(seed)
    pairs=[[pair_axis(n,gen,d.device) for n in d.shape] for _,_,d in mats]
    a,b=[slopes(mats,pairs,gs) for gs in gradients]
    lengths=[len(u) for pair in pairs for u,_,_ in pair]
    tie=torch.cat([r for pair in pairs for _,_,r in pair]).to(a)
    budget=rate*b.abs().sum()
    signs,dual=choose(tie if random else a,b,tie,budget)
    assert b@signs<=-budget and (signs.abs()==1).all()
    parts=iter(signs.split(lengths))
    axes=[[(u,v,{"s":next(parts)}) for u,v,_ in pair] for pair in pairs]
    return axes,dict(dual=dual,proxy=float(a@signs),protect=float(b@signs),
                     required=float(budget))


def objectives(logits,y,teacher,params):
    # Teacher probabilities have zero mass outside their original support.
    support=teacher.size(1)
    a=-(logits.log_softmax(-1)[:,:support]*teacher).sum(-1).mean()
    target=y[:,None]
    b=(logits.scatter(1,target,float("-inf")).logsumexp(-1)
       -logits.gather(1,target).flatten()).mean()
    return [[g.detach().reshape(len(g),-1) for g in
             torch.autograd.grad(loss,params,retain_graph=j==0)]
            for j,loss in enumerate((a,b))]


def passes(pre,post,cfg):
    return (post["correct"]>=pre["correct"] and
            post["ce"]<=pre["ce"]+cfg["ce_slack"])


class MatrixStep:
    """The proposal optimizer owns its moments. Rotation acts only on parameters."""
    def __init__(self,opt,params,writable,anchor,model,cfg,steps,arm,measure,teacher_size):
        self.opt=opt
        self.params=params
        self.writable=writable
        self.anchor=anchor
        lookup={id(p):a for p,a in zip(writable,anchor)}
        self.start=[lookup[id(p)].reshape(len(p),-1) for p in params]
        assert all(p.ndim in (2,4) for p in params)
        self.model=model
        self.cfg=cfg
        self.arm=arm
        self.measure=measure
        self.teacher_size=teacher_size
        self.i=0
        self.marks={round(steps*j/cfg["turns"]):j for j in range(1,cfg["turns"]+1)}
        self.log=[]

    def step(self,batch,read_before):
        self.opt.step()
        self.i+=1
        if self.i not in self.marks:
            return
        tick=self.marks[self.i]
        last=tick==self.cfg["turns"]
        if self.arm=="base" and not last:
            return
        flags=[(m,m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            if last and self.arm in ("base","online"):
                read_before()
            t=now()
            with strict():
                diag=self.correct(batch,tick)
            self.log.append(dict(step=self.i,tick=tick,seconds=now()-t,**diag))
        finally:
            for m,flag in flags:
                m.training=flag

    def correct(self,batch,tick):
        cfg=self.cfg
        live=capture(self.writable)
        with torch.no_grad():
            try:
                put(self.writable,self.anchor)
                z,_=batch()
                teacher=z[:,:self.teacher_size].softmax(-1)
            finally:
                put(self.writable,live)
        z,y=batch()
        grads=objectives(z,y,teacher,self.params)
        mats=[]
        sizes=[]
        for p,a in zip(self.params,self.start):
            anchor=a.double()
            d=p.detach().reshape_as(anchor).double()-anchor
            mats.append((p,anchor,d))
            sizes.append(d.norm())
        active=torch.stack(sizes).gt(0).tolist()
        gradients=[[g for g,use in zip(group,active) if use] for group in grads]
        mats=[mat for mat,use in zip(mats,active) if use]
        assert mats
        axes,info=directions(mats,gradients,cfg["plane_seed"]+tick,cfg["reserve"],self.arm=="random")
        pre=self.measure()
        angle=0
        attempts=[]
        for q in cfg["angles"][:-1]:
            cert=apply(mats,axes,"s","both",q,cfg["spectrum_tolerance"])
            post=self.measure()
            ok=passes(pre,post,cfg)
            attempts.append(dict(angle=q,ok=ok,**post,**cert))
            if ok:
                angle=q
                break
        if not angle:
            put(self.writable,live)
            assert all(torch.equal(x,p) for p,x in zip(self.writable,live))
        return dict(n=len(y),matrices=len(mats),pre=pre,angle=angle,attempts=attempts,**info)
