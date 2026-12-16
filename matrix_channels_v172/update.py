"""A matrix step with a single network-wide first-order constraint."""
from collections import defaultdict
import math
import torch
from anchors import Bank,normalize,probes,store
from geometry import Metric,cubic,inner,prepare,solve


def flat(t):
    w=t.reshape(t.shape[0],-1)
    return w if w.shape[0]<=w.shape[1] else w.T


def batch(params,gradient=False):
    return torch.stack([flat(p.grad if gradient else p) for p in params])


class Operator:
    def __init__(self,model,stage,seed,rule,book,config,record):
        assert rule in ("empty","mixed","unsigned","signed")
        assert (book is None if not stage else book.tasks==stage)
        self.stage,self.rule,self.book=stage,rule,book
        self.model=model
        self.eta=config["rate"]
        self.penalty=config["penalty"]
        self.vectors=[]
        groups=defaultdict(list)
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if p.ndim<2 or min(flat(p).shape)<2:
                self.vectors.append(p)
            else:
                groups[flat(p).shape].append(p)
        self.groups=list(groups.values())
        assert self.groups
        example=self.groups[0][0]
        self.device=example.device
        self.metric=Metric(example.device,example.dtype)
        self.count=sum(map(len,self.groups))
        self.seeds=[seed+10141*stage+61*i for i in range(len(self.groups))]
        self.ranks=[min(config["rank"],m-1) for m,n in groups]
        self.entry=[]
        if record:
            with torch.no_grad():
                self.entry=[probes(batch(ps),r,s) for ps,r,s in zip(self.groups,self.ranks,self.seeds,strict=True)]
        self.memory=[] if rule=="empty" or not stage else [normalize(x) for x in book.memories]
        self.vector_rate=-self.eta*cubic(example.new_ones(()))*(.25 if stage else 1.)
        self.calls=0
        self.graph=None
        self.total=torch.zeros(8,device=self.device,dtype=torch.float64)
        self.peak=self.total.clone()
        self.first=None

    def kernel(self):
        points=[]
        blocks=[]
        proposals=[]
        budgets=[]
        for i,ps in enumerate(self.groups):
            w=batch(ps)
            g=batch(ps,True)
            points.append((w,g))
            m=self.metric(g)
            if self.memory:
                blocks.append(prepare(g,w,self.memory[i],m,self.eta,self.rule!="unsigned"))
            else:
                d=-self.eta*(m@g)
                proposals.append(d)
                budgets.append(-self.eta*inner(g,d).double().sum())
        if self.memory:
            proposals,obs,budget=solve(blocks,self.penalty)
        else:
            budget=torch.stack(budgets).sum()
            obs=self.total.new_zeros(5)
            obs[1].fill_(1.)
        work=[]
        for (w,g),ps,d in zip(points,self.groups,proposals,strict=True):
            y=w+d
            work.append(torch.cat((inner(g,d),inner(g,y-w)),dim=-1).reshape(-1,2))
            for p,x in zip(ps,y.unbind(0),strict=True):
                view=flat(p)
                view.copy_(x)
        for p in self.vectors:
            p.add_(self.vector_rate*p.grad)
        spent=-self.eta*torch.cat(work,0).double().sum(0)
        errors=(spent-budget).abs()/budget.clamp_min(1e-24)
        values=torch.cat((obs,errors,budget.reshape(1)))
        self.total.add_(values)
        self.peak.copy_(torch.maximum(self.peak,values))

    @torch.no_grad()
    def step(self):
        if self.device.type!="cuda" or self.calls<5:
            self.kernel()
            if not self.calls:
                self.first=self.total.clone()
        else:
            if self.graph is None:
                self.addresses=[p.grad.data_ptr() for p in self.model.parameters() if p.requires_grad]
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.kernel()
            else:
                assert self.addresses==[p.grad.data_ptr() for p in self.model.parameters() if p.requires_grad]
            self.graph.replay()
        self.calls+=1

    @torch.no_grad()
    def finish(self):
        self.graph=None
        assert self.calls>0
        names=("coverage","multiplier","return_fraction","return_credit","root_error",
               "proposal_error","write_error","budget")
        def read(t):
            out=dict(zip(names,t.tolist(),strict=True))
            assert all(math.isfinite(x) for x in out.values())
            return out
        stats=dict(steps=self.calls,stored=self.count,first=read(self.first),mean=read(self.total/self.calls),
                   peak=read(self.peak),merge_error=0.,history_used=bool(self.memory))
        z=stats["peak"]
        assert z["coverage"]<1.0001 and z["multiplier"]<=1+self.penalty
        assert z["root_error"]<1e-5 and z["proposal_error"]<1e-4,stats
        bank=self.book
        if self.entry:
            histories=[]
            for i,ps in enumerate(self.groups):
                data,err=store(batch(ps),self.entry[i],None if not bank else bank.memories[i],
                               self.ranks[i],self.seeds[i],self.rule=="mixed")
                stats["merge_error"]=max(stats["merge_error"],err)
                histories.append(data)
            bank=Bank(self.stage,histories)
            exact=0
            for ps,r in zip(self.groups,self.ranks,strict=True):
                m,n=flat(ps[0]).shape
                exact+=2*r*(m+n+1)*len(ps)*ps[0].element_size()
            assert bank.nbytes==exact
        return bank,stats
