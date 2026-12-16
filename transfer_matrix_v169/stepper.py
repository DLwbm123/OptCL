"""Grouped implementation. Parameter identities and expansion belong to the caller."""
import math
import torch
from backend import (cfg,base,study,flat,basis,mean_turn,tr,norm,dot,sq,scalar,
                     factors,solve_both,spread,mixture,pressure,split,unpack,two_prices,distribute)
from inside import solve
import coherence

BUDGET={"previous","joint","joint_length"}
WITHIN={"inside","length"}
PATH={"path","joint","joint_length"}


class Bank:
    def __init__(self,stage,left,right,drift):
        self.tasks=stage+1
        self.left,self.right,self.drift=left,right,drift
        values=right+drift+[v for group in left for v in group]
        assert all(t.shape[0]==self.tasks for group in left for t in group)
        assert len(drift)==len(left) and len(left)<=len(right)
        assert all(torch.isfinite(t).all() for t in values)
        self.nbytes=sum(x.numel()*x.element_size() for x in values)


class Update:
    """An unbatched matrix may represent a new block which shares only the right history."""
    def __init__(self,net,layout,prior,stage,seed,rule,record=True):
        self.net=net
        self.groups,self.fresh,self.vectors,self.bias=layout
        self.stage,self.rule,self.record=stage,rule,record
        self.count=0
        self.capture=None
        self.prior=prior
        self.temporal=rule in PATH
        assert rule in BUDGET|WITHIN|PATH|{"base"}
        if self.temporal:
            self.activity=torch.zeros(5,device="cuda",dtype=torch.float64)
        self.lr=-base.RATE*scalar(torch.ones((),device="cuda")*cfg["gamma"])
        assert (prior is None and stage==0) or prior.tasks==stage
        self.dim=[(len(ps),*flat(ps[0]).shape) for ps in self.groups]
        self.dim.extend([tuple(p[-w:].shape) for p,w in self.fresh])
        self.ranks=[min(cfg["rank"],m-1) for *_,m,n in self.dim]
        assert min(self.ranks)>0
        self.keep=torch.tensor([True]*sum(map(len,self.groups))+[False]*len(self.fresh),device="cuda")
        self.issue=torch.zeros(5,device="cuda",dtype=torch.float64)
        self.measured=torch.zeros(9,device="cuda",dtype=torch.float64)
        self.cost=torch.zeros(8,device="cuda",dtype=torch.float64)
        self.history=[]
        self.sig=[]
        if stage:
            self.scale=math.sqrt(stage)
            self.v=[v/self.scale for v in prior.right]
            self.debt=[v/self.scale for v in prior.drift]
            for i,(p,w) in enumerate(self.fresh,len(self.groups)):
                self.debt.append(p.detach()[-w:]@self.v[i])
            self.history=prior.left
            self.coords=[]
            if self.temporal:
                assert len(prior.sums)==len(self.groups)
            if rule in BUDGET|WITHIN|PATH:
                for (_,y,t,_,_),v in zip(prior.left,prior.right):
                    l,d,_=unpack(y,t)
                    self.coords.append((split(l,stage),tr(split(tr(d),stage)),split(v,stage)))
            self.sig=self.signatures()
            self.omega,self.acc=self.sketched(seed+cfg["current_seed"],True)
        if record:
            self.rr,self.rs=self.sketched(seed+cfg["omega_seed"],True)
            self.ll,self.ls=self.sketched(seed+878,False)

    def sketched(self,seed,right):
        gen=torch.Generator(device="cuda").manual_seed(seed)
        blocks=self.dim if right else self.dim[:len(self.groups)]
        probes=[torch.randn(*prefix,n if right else m,r,device="cuda",generator=gen)
                for (*prefix,m,n),r in zip(blocks,self.ranks)]
        return probes,[torch.zeros_like(u) for u in probes]

    @torch.no_grad()
    def signatures(self):
        values=[]
        for i,ps in enumerate(self.groups):
            w=torch.stack([flat(p) for p in ps])
            _,y,t,_,_=self.history[i]
            values.extend((t-tr(y)@w,self.debt[i]-w@self.v[i]))
            if self.coords:
                l,f,_=self.coords[i]
                values.append(f-tr(l)@w.unsqueeze(0))
        for i,(p,n) in enumerate(self.fresh,len(self.groups)):
            values.append(self.debt[i]-p[-n:]@self.v[i])
        return values

    def finish_window(self):
        self.c=[basis(s) for s in self.acc]
        self.inv=[factors(v,c,cfg["lambda"]) for v,c in zip(self.v,self.c)]
        del self.omega,self.acc

    def proposal(self,i,g,ready):
        b,h,_=study.high(g,base.RATE)
        s,_=spread(g,b,cfg["rho"])
        if self.stage:
            p=pressure(b,self.prior.right[i]).clamp_min(1.)
            s=mixture(b,s,p/(1+p))
        else:
            s=mixture(b,s,.5)
        if self.record:
            self.rs[i].add_((tr(s)@(s@self.rr[i]))/sq(s).clamp_min(1e-25))
        if not self.stage:
            return s,None
        shared=i<len(self.groups)
        if shared:
            x,stats=mean_turn(s,h,g,self.history[i])
            self.issue[0].copy_(torch.maximum(self.issue[0],stats[...,1:2].abs().max()))
        else:
            x=s
        progress=dot(g,x-b).abs()/dot(g,b).abs().clamp_min(1e-19)
        self.issue[1].copy_(torch.maximum(self.issue[1],progress.max()))
        v,d=self.v[i],self.debt[i]
        if ready:
            c=self.c[i]
            z,r,_=solve_both(g,x,v,d,c,*self.inv[i],cfg["cap"])
            change=(x+z)-x
            bound=torch.cat((dot(g,change).abs()/dot(g,x).abs().clamp_min(1e-19),
                         norm(change@c)/norm(x).clamp_min(1e-25),
                         (sq(r+change@v)-sq(r)).relu()/(sq(r)+1e-12)),dim=-1)
            self.issue[2].copy_(torch.maximum(self.issue[2],bound.max()))
            x=x+z
        else:
            self.acc[i].add_((tr(x)@(x@self.omega[i]))/sq(x).clamp_min(1e-25))
        price=None
        if shared and self.coords:
            l,f,q=self.coords[i]
            d=split(d,self.stage)*self.scale
            if ready and self.rule in WITHIN:
                x,obs=solve(x,g,c,l,f,q,d,self.rule)
                self.measured.add_(obs[...,:9].reshape(-1,9).double().sum(0))
                self.issue[3].copy_(torch.maximum(self.issue[3],obs[...,9:].max()))
            if self.rule in BUDGET:
                price=two_prices(x,l,f,q,d)[1].flatten()
        return x,price

    def accumulate(self,state,increment):
        """Default arithmetic for the three linear coordinates of the actual write."""
        state.add_(increment)

    def kernel(self,ready):
        batches=[]
        for ps in self.groups:
            batches.append((torch.stack([flat(p.grad) for p in ps]),torch.stack([flat(p) for p in ps])))
        for p,n in self.fresh:
            batches.append((p.grad[-n:],p[-n:].clone()))
        changes,work,risk=[],[],[]
        for i,(g,w) in enumerate(batches):
            x,p=self.proposal(i,g,ready)
            changes.append(x)
            if self.stage and self.rule in BUDGET:
                weight=(-dot(g,x)).clamp_min(0.).flatten()
                work.append(weight)
                risk.append(p if p is not None else torch.zeros_like(weight))
        scale=None
        if work:
            work,risk=torch.cat(work),torch.cat(risk)
            scale,ratio,cost,error=distribute(work,risk,self.keep)
            self.issue[4].copy_(torch.maximum(self.issue[4],error))
            filled=self.keep*work
            new=work-filled
            self.cost.add_(torch.stack([work.sum(),work@scale,new.sum(),new@scale,
                         (filled@scale)/filled.sum().clamp_min(1e-20),scale[-1] if self.fresh else ratio*0,
                         ratio,cost]).double())
        n0=0
        for i,((g,w),x) in enumerate(zip(batches,changes)):
            if i<len(self.groups):
                ps=self.groups[i]
                if scale is not None:
                    x=x*scale[n0:n0+len(ps),None,None]
                    n0+=len(ps)
                if self.stage and ready and self.temporal:
                    l,f,q=self.coords[i]
                    d=split(self.debt[i],self.stage)*self.scale
                    x,obs,activity=coherence.solve(x,g,self.c[i],l,f,q,d,self.prior.sums[i],
                                  cfg["cap"],self.rule=="joint_length")
                    self.activity.add_(activity.reshape(-1,5).double().sum(0))
                    self.measured.add_(obs[...,:9].reshape(-1,9).double().sum(0))
                    self.issue[3].copy_(torch.maximum(self.issue[3],obs[...,9:].max()))
                for p,z in zip(ps,x.unbind()):
                    flat(p).add_(z)
                delta=torch.stack([flat(p) for p in ps])-w
                if self.stage:
                    _,y,t,_,_=self.history[i]
                    self.accumulate(t,tr(y)@delta)
                    if self.coords:
                        l,f,q=self.coords[i]
                        self.accumulate(f,tr(l)@delta.unsqueeze(0))
                        if self.temporal:
                            coherence.add_actual(delta,l,q,self.prior.sums[i])
                if self.record:
                    self.ls[i].add_((delta@(tr(delta)@self.ll[i]))/sq(delta).clamp_min(1e-23))
            else:
                p,n=self.fresh[i-len(self.groups)]
                if scale is not None:
                    x=x*scale[n0]
                    n0+=1
                p[-n:].add_(x)
                delta=p[-n:]-w
            if self.stage:
                self.accumulate(self.debt[i],delta@self.v[i])
        if scale is not None:
            assert n0==len(scale)
        for p in self.vectors:
            p.add_(p.grad*(self.lr*.25 if self.stage else self.lr))
        for p,n in self.bias:
            p[-n:].add_(p.grad[-n:]*self.lr)

    def zero_grad(self):
        self.net.zero_grad(set_to_none=False)

    @torch.no_grad()
    def step(self):
        ready=self.stage>0 and self.count>=cfg["window"]
        warm=cfg["window"] if self.stage else 0
        if self.count<warm+5:
            self.kernel(ready)
        else:
            if self.capture is None:
                self.addresses=[p.grad.data_ptr() for p in self.net.parameters()]
                self.capture=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.capture):
                    self.kernel(ready)
            else:
                assert self.addresses==[p.grad.data_ptr() for p in self.net.parameters()]
            self.capture.replay()
        self.count+=1
        if self.stage and self.count==cfg["window"]:
            self.finish_window()

    @torch.no_grad()
    def verify(self,n):
        assert n==self.count and n>cfg["window"]
        errors=self.issue.tolist()
        assert torch.isfinite(self.issue).all() and max(errors)<1e-4,errors
        delta=max(((u-v).abs().max().item() for u,v in zip(self.sig,self.signatures())),default=0.) if self.stage else 0.
        assert delta<1e-4,delta
        assert all(torch.isfinite(p).all() for p in self.net.parameters())
        obs=dict(steps=self.count,errors=errors,signature=delta,
                 stored=int(self.keep.sum()),added=len(self.fresh))
        if self.stage and (self.rule in WITHIN or self.temporal):
            xx,zz,raw,trial,applied,yy,work,real,touched=self.measured.tolist()
            assert xx>0 and work>0 and raw>0 and trial<=raw+1e-6
            obs["inside"]=dict(norm2=xx,correction2=zz,before=raw,proposal=trial,applied=applied,
                     written2=yy,work=work,final_work=real,touched=touched,
                     count=obs["stored"]*(n-cfg["window"]))
            if self.temporal:
                obs["activity"]=self.activity.tolist()
                obs["paths"]=[coherence.snapshot(l,f,v,split(self.debt[i],self.stage)*self.scale,
                               self.prior.sums[i]) for i,(l,f,v) in enumerate(self.coords)]
        if self.stage and self.rule in BUDGET:
            w,t,a,b,p,q,r,c=self.cost.tolist()
            assert w>0 and abs(w-t)<1e-4*w
            obs["budget"]=dict(work=w,final_work=t,new=a,new_final=b,old_scale=p/n,
                               fresh_scale=q/n,ratio=r/n,cost=c/n)
        return obs
