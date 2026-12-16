"""Observe an optimizer's actual parameter step without changing its objective."""
from contextlib import contextmanager
import random
import torch
import torch.nn.functional as F


@contextmanager
def use(rng):
    state=random.getstate()
    random.setstate(rng.getstate())
    try:
        yield
    finally:
        rng.setstate(random.getstate())
        random.setstate(state)


def install(original,track,seed,probes):
    update_rng=random.Random(seed)
    extra_rng=random.Random(seed+117893)
    class Replay(original):
        def __init__(self,**kw):
            super().__init__(**kw)
            assert (self.alpha,self.beta,self.temperature,self.replay_batch_size,self.buffer.capacity)==(.25,.25,2.,16,200)
            track.replay=self
            draw=self.buffer.sample
            def sample(count,device):
                data=draw(count,device)
                if track.calls<1420:
                    y=data[1]
                    assert len(y)==16
                    track.sample_counts.add_((y[:,None]//2==track.classes).sum(0))
                    if track.calls in probes:
                        self.batch=data
                return data
            self.buffer.sample=sample

        def replay_loss(self,model,device):
            if track.calls==1420:
                # Extra boundary scoring in the original reference implementation.
                with use(extra_rng):
                    return super().replay_loss(model,device)
            with use(update_rng):
                if track.calls not in probes:
                    return super().replay_loss(model,device)
                captured=[]
                h=model.register_forward_hook(lambda m,a,b:captured.append(b))
                try:
                    loss=super().replay_loss(model,device)
                finally:
                    h.remove()
                assert len(captured)==1
                _,y,stored=self.batch
                del self.batch
                output=captured[0]
                soft=(output-stored/self.temperature).square().mean(1)
                hard=F.cross_entropy(output,y,reduction="none")
                terms=self.alpha*soft+self.beta*hard
                assert torch.allclose(terms.detach().mean(),loss.detach(),rtol=1e-5,atol=1e-6)
                mask=y//2<track.phase
                assert track.pending is None
                old=torch.autograd.grad((mask*terms).mean(),track.parameters,retain_graph=True)
                track.pending=dict(old=old,n_old=int(mask.sum()))
                return loss

        def observe(self,inputs,labels,logits):
            if track.phase and track.calls in probes:
                now=torch.autograd.grad(F.cross_entropy(logits,labels),track.parameters,retain_graph=True)
                track.pending.update(now=now)
            with use(update_rng):
                super().observe(inputs,labels,logits)
    return Replay


@torch.no_grad()
def direction(params,before,probe):
    items=[]
    for p,w,g,h in zip(params,before,probe["now"],probe["old"],strict=True):
        step=(p-w).flatten()
        a=g.flatten()
        b=h.flatten()
        items.append(torch.stack([step@step,a@a,b@b,-(a@step),-(b@step),a@b]))
    parts=torch.stack(items).double()
    mask=[j for j,p in enumerate(params) if p.ndim>=2]
    assert len(mask)==22
    def record(v):
        z,x,y,a,b,inner=v.tolist()
        assert z>0 and x>0 and y>=0
        return dict(norm=z**.5,new_descent=a,old_descent=b,new_cos=a/(z*x)**.5,
                    old_cos=b/(z*y)**.5 if y else None,gradient_cos=inner/(x*y)**.5 if y else None)
    return dict(old_samples=probe["n_old"],all=record(parts.sum(0)),matrices=record(parts[mask].sum(0)))


def wrap(track,opt,stage,probes):
    track.phase=stage
    track.parameters=list(track.model.parameters())
    track.sample_counts=torch.zeros(5,device="cuda",dtype=torch.long)
    track.classes=torch.arange(5,device="cuda")
    track.observations=[]
    track.pending=None
    update=opt.step
    def step(*args,**kwargs):
        i=track.calls
        active=bool(stage and i in probes)
        assert active==(track.pending is not None)
        if active:
            before=[p.detach().clone() for p in track.parameters]
        result=update(*args,**kwargs)
        if active:
            stats=direction(track.parameters,before,track.pending)
            track.observations.append(dict(step=i+1,**stats))
            track.pending=None
        return result
    opt.step=step
    return opt
