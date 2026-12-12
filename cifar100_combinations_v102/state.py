"""Online EWC and a growing-head reservoir. No held-out data are accepted."""
import random
import torch
from torch.nn import functional as F


def backbone(model):
    return [(name,x) for name,x in model.named_parameters() if not name.startswith("fc.")]


class Diagonal:
    def __init__(self,coefficient,samples,mode):
        assert mode=="online"
        self.weight=coefficient
        self.cap=samples
        self.fisher={}
        self.center={}
        self.total=0

    def penalty(self,model):
        terms=[(self.fisher[n]*(p-self.center[n]).square()).sum() for n,p in backbone(model)]
        return sum(terms)*(.5*self.weight)

    def consolidate(self,model,batches,labels,known):
        model.eval()
        items=backbone(model)
        self.center={name:x.detach().clone() for name,x in items}
        add={k:torch.zeros_like(v) for k,v in self.center.items()}
        count=0
        # Empirical diagonal of the batch-mean gradient, as in the frozen reference.
        for x,y in batches:
            x,y=x[:self.cap-count],y[:self.cap-count]
            if not len(x):
                break
            logits=model(x)[:,known:]
            target=labels[y]-known
            grad=torch.autograd.grad(F.cross_entropy(logits,target),[p for _,p in items])
            for (key,_),g in zip(items,grad):
                add[key].addcmul_(g,g,value=len(y))
            count+=len(y)
            if count==self.cap:
                break
        assert count==self.cap
        for name,p in add.items():
            if name in self.fisher:
                self.fisher[name].add_(p/count)
            else:
                self.fisher[name]=p/count
        s=torch.stack([x.double().sum() for x in self.fisher.values()]).sum()
        assert torch.isfinite(s) and s>0
        self.total+=count

    def stats(self):
        n=sum(p.nbytes for p in self.fisher.values())+sum(p.nbytes for p in self.center.values())
        return dict(memory=n,examples=self.total)


class Reservoir:
    def __init__(self,seed,capacity,replay,alpha,beta,temperature):
        assert temperature==1 and capacity>=replay
        self.max=capacity
        self.batch=replay
        self.alpha=alpha
        self.beta=beta
        self.rng=random.Random(seed)
        self.total=0
        self.draws=0
        self.writes=0
        self.data=()

    def writes_for(self,n):
        # Resolve duplicate indices in stream order before a parallel CUDA write.
        slots={}
        for i in range(n):
            self.total+=1
            pos=self.total-1 if self.total<=self.max else self.rng.randrange(self.total)
            if pos<self.max:
                slots[pos]=i
        return slots

    @torch.no_grad()
    def observe(self,x,y,z):
        k=z.shape[1]
        assert 10<=k<=100 and k%10==0
        if not self.data:
            self.data=(x.new_zeros((self.max,*x.shape[1:])),y.new_zeros(self.max),
                       x.new_zeros((self.max,100),dtype=torch.float32),y.new_zeros(self.max))
        slots=self.writes_for(len(x))
        if slots:
            a,b,c,d=self.data
            pos=torch.tensor(list(slots),device=x.device)
            src=torch.tensor(list(slots.values()),device=x.device)
            a[pos]=x[src]
            b[pos]=y[src]
            c[pos]=F.pad(z[src].float(),(0,100-k))
            d[pos]=k
            self.writes+=len(pos)

    def loss(self,model):
        x,y,z,n=self.data
        draw=self.rng.sample(range(min(self.max,self.total)),self.batch)
        self.draws+=len(draw)
        ix=torch.tensor(draw,device=x.device)
        live=model(x[ix]).float()
        width=live.shape[1]
        mask=torch.arange(width,device=x.device)[None,:]<n[ix,None]
        mse=((live-z[ix,:width]).square()*mask).sum(1)/n[ix]
        hard=F.cross_entropy(live,y[ix])
        return self.alpha*mse.mean()+self.beta*hard

    def stats(self):
        a,b,c,d=self.data
        used=min(self.max,self.total)
        assert (b[:used]<d[:used]).all()
        return dict(memory=sum(p.nbytes for p in self.data),seen=self.total,filled=used,
                    draws=self.draws,writes=self.writes,counts=torch.bincount(b[:used],minlength=100).tolist())
