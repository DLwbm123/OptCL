"""Finite classification boundary loss for disjoint matrix rotations."""
import torch
from torch.nn import functional as F


def borders(logits,y,new):
    z=logits.float()
    assert torch.isfinite(z).all() and torch.isin(y,new).all()
    assert len(new)>1 and bool((new[1:]>new[:-1]).all())
    target=z.gather(1,y[:,None])
    inside=z.index_select(1,new).masked_fill(new[None,:]==y[:,None],-torch.inf)
    inner,which=inside.max(1)
    outer,col=z.index_fill(1,new,-torch.inf).max(1)
    rivals=torch.stack((new[which],col),1)
    margin=(target-torch.stack((inner,outer),1)).double()
    won=(margin>0)|((margin==0)&(y[:,None]<rivals))
    assert torch.equal(won.all(1),z.argmax(1)==y)
    return margin,won,rivals


def penalty(initial,now):
    m,won,_=initial
    u,after,_=now
    eligible=won.all(1)
    d=(m-u).relu()
    # Initially tied winners: preserve the exact decision, never divide by zero.
    denom=torch.where(m>0,m+d,torch.ones_like(m))
    fraction=torch.where(m>0,2*d/denom,(~after).double())
    pair=fraction*eligible[:,None]
    both=pair.amax(1)
    lost=eligible&~after.all(1)
    assert bool((both>=lost.double()).all()) and bool((both<=2.).all())
    return pair,both


def objective(logits,y,new,initial):
    current=borders(logits,y,new)
    side,joint=penalty(initial,current)
    return current,dict(within_only=side[:,0],cross_only=side[:,1],boundary=joint,
                        cross_entropy=F.cross_entropy(logits.float(),y,reduction="none").double())


def stats(initial,current,metrics,energy):
    n=len(initial[0])
    old=initial[1].all(1)
    new=current[1].all(1)
    flip=old&~new
    inside=~current[1][:,0]&old
    outside=~current[1][:,1]&old
    changed=initial[2]!=current[2]
    z={k:float(v.double().mean()) for k,v in metrics.items()}
    assert z["boundary"]+1.e-12>=float(flip.sum())/n
    return dict(n=n,correct=int(new.sum()),lost=int(flip.sum()),won=int((~old&new).sum()),
        inside=int(inside.sum()),outside=int(outside.sum()),both=int((inside&outside).sum()),
        switched_in=int((changed[:,0]&old).sum()),switched_out=int((changed[:,1]&old).sum()),
        tied=int(((initial[0]==0).any(1)&old).sum()),energy=energy,**z)


def order(measured,term,old_value):
    return measured[term],measured["lost"],-measured["correct"],-old_value


def accept(measured,incumbent,term):
    return (measured["correct"]>=incumbent["correct"] and measured["lost"]<=incumbent["lost"]
            and measured[term]<=incumbent[term])
