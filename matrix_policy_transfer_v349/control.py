"""Batched policy sampling, value targets and PPO updates on a single CUDA device."""
import math
import torch
from torch import nn
from common import plan
from lib.optimizer import ContinualMatrix

D="cuda"
N,T,B,M=plan["worlds"],plan["rollout"],plan["buffer"],plan["batch"]
U=plan["epochs"]*(B//M)
assert N*T==B and M==128 and U==160
SQ=math.log(2.*math.pi)


def generator(seed):
    return torch.Generator(device=D).manual_seed(seed)


class Pair(nn.Module):
    def __init__(self,seed):
        super().__init__()
        rng=generator(seed)
        def mlp(k):
            net=nn.Sequential(nn.Linear(111,256,device=D),nn.ReLU(),nn.Linear(256,256,device=D),nn.ReLU(),
                              nn.Linear(256,k,device=D))
            for layer in net:
                if isinstance(layer,nn.Linear):
                    bound=math.sqrt(3/layer.in_features)
                    nn.init.uniform_(layer.weight,-bound,bound,generator=rng)
                    nn.init.zeros_(layer.bias)
            return net
        self.actor=mlp(8)
        self.val=mlp(1)
        self.stdlog=nn.Parameter(torch.zeros(8,device=D))
        assert sum(p.numel() for p in self.parameters())==191249

    def value(self,x):
        return self.val(x).flatten()

    def logprob(self,mean,action):
        z=(action-mean)*(-self.stdlog).exp()
        return (-.5*(z.square()+SQ)-self.stdlog).sum(-1)


def make_update(model,rule):
    if rule=="tuned":
        return torch.optim.Adam(model.parameters(),capturable=True,fused=True,**plan["adam"])
    assert rule in ("full","free")
    options=dict(plan["options"])
    if rule=="free":
        options["penalty"]=0.
    return ContinualMatrix(model.parameters(),**options)


def start_counter(opt):
    # In captured updates the sign is a function of the device step counter.
    for s in opt.state.values():
        if "count" in s:
            s["count"]=torch.tensor(s["count"],device=D,dtype=torch.int64)


def count_steps(opt):
    v=[s["count"] if "count" in s else s["step"] for s in opt.state.values()]
    counts=torch.stack([torch.as_tensor(x,device=D) for x in v])
    assert int(counts.min())==int(counts.max())
    return int(counts.max())


def gae(r,done,v,tail):
    last=torch.zeros_like(tail)
    a=torch.empty_like(v)
    for j in reversed(range(r.shape[0])):
        not_done=(~done[j]).float()
        last=r[j]+plan["gamma"]*not_done*(tail+plan["gae"]*last)-v[j]
        a[j].copy_(last)
        tail=v[j]
    return a+v,(a-a.mean())/a.std().clamp_min(1.e-8)


class World:
    """No environment state or actions enter the optimizer."""
    def __init__(self,sim):
        self.sim=sim
        self.age=torch.zeros(N,device=D,dtype=torch.int32)
        self.returns=torch.zeros((N,5),device=D)
        self.maxima=torch.zeros(3,device=D)

    @torch.no_grad()
    def reset(self,surface,seed):
        self.rng=generator(seed)
        self.sim.set_surface(surface)
        self.sim.reset_all()
        self.returns.zero_()
        self.age.zero_()
        self.maxima.zero_()
        q,p=self.noise(1)
        self.put(torch.ones(N,dtype=torch.bool,device=D),q[0],p[0])

    def noise(self,n):
        q=self.sim.home+torch.empty(n,N,15,device=D).uniform_(-.1,.1,generator=self.rng)
        q[:,:,3:7]=nn.functional.normalize(q[:,:,3:7],dim=2)
        p=torch.randn(n,N,14,device=D,generator=self.rng)*.1
        return q,p

    def put(self,mask,q,v):
        s=self.sim
        col=mask[:,None]
        s.qpos.copy_(torch.where(col,q,s.qpos))
        s.qvel.copy_(torch.where(col,v,s.qvel))
        s.qacc.masked_fill_(col,0.)
        s.qacc_warmstart.masked_fill_(col,0.)
        s.cfrc_ext.masked_fill_(col[:,:,None],0.)
        s.ctrl.masked_fill_(col,0.)
        s.time.masked_fill_(mask,0.)
        self.returns.masked_fill_(col,0.)
        self.age.masked_fill_(mask,0)

    @torch.no_grad()
    def tick(self,action,reset_q,reset_v):
        s=self.sim
        before=s.qpos[:,0].clone()
        s.advance(action)
        rate=(s.qpos[:,0]-before)/s.dt
        ctrl=.5*action.square().sum(1)
        contact=.0005*s.cfrc_ext.clamp(-1.,1.).square().sum((1,2))
        reward=rate+1.-ctrl-contact
        self.age.add_(1)
        self.returns.add_(torch.stack([reward,rate,ctrl,contact,torch.ones_like(reward)],dim=1))
        height=s.qpos[:,2]
        done=(height<.2)|(height>1.)|(self.age>=1000)
        result=self.returns*done[:,None]
        finite=torch.isfinite(reward)&torch.isfinite(s.qpos).all(1)&torch.isfinite(s.qvel).all(1)
        high=torch.stack([s.nacon.max(),s.nefc.max(),(~finite).sum()]).float()
        self.maxima.copy_(torch.maximum(self.maxima,high))
        self.put(done,reset_q,reset_v)
        return reward,done,result

    def check(self):
        contacts,constraints,failure=self.maxima.tolist()
        assert failure==0 and contacts<N*32 and constraints<192,(contacts,constraints,failure)
        return dict(contacts=int(contacts),constraints=int(constraints))


class Trainer:
    def __init__(self,world,model,opt,seed):
        self.w=world
        self.net=model
        self.opt=opt
        self.rng=generator(seed)
        self.graph=None
        self.x=torch.empty(T,N,111,device=D)
        self.u=torch.empty(T,N,8,device=D)
        self.old=torch.empty(T,N,device=D)
        self.values=torch.empty_like(self.old)
        self.reward=torch.empty_like(self.old)
        self.done=torch.empty(T,N,device=D,dtype=torch.bool)
        self.target=torch.empty_like(self.old)
        self.adv=torch.empty_like(self.old)
        self.totals=torch.zeros(6,device=D,dtype=torch.float64)
        self.diagnostics=torch.zeros(7,device=D)
        self.order=torch.empty(U,M,device=D,dtype=torch.long)
        self.pos=torch.zeros(1,device=D,dtype=torch.long)

    @torch.no_grad()
    def collect(self):
        eps=torch.randn(T,N,8,device=D,generator=self.rng)
        qs,vs=self.w.noise(T)
        for t in range(T):
            obs=self.w.sim.observe()
            self.x[t].copy_(obs)
            mu=self.net.actor(obs)
            a=mu+self.net.stdlog.exp()*eps[t]
            self.u[t].copy_(a)
            self.old[t].copy_(self.net.logprob(mu,a))
            self.values[t].copy_(self.net.value(obs))
            r,end,total=self.w.tick(a,qs[t],vs[t])
            self.reward[t].copy_(r)
            self.done[t].copy_(end)
            self.totals[:5].add_(total.double().sum(0))
            self.totals[5].add_(end.sum())
        next_value=self.net.value(self.w.sim.observe())
        target,adv=gae(self.reward,self.done,self.values,next_value)
        self.target.copy_(target)
        self.adv.copy_(adv)
        self.order.copy_(torch.rand(plan["epochs"],B,device=D,generator=self.rng).argsort(1).view(U,M))
        self.pos.zero_()

    def minibatch(self):
        rows=self.order.index_select(0,self.pos).flatten()
        self.pos.add_(1)
        def read(z):
            return z.flatten(0,1).index_select(0,rows)
        x,y,old,actions,adv=map(read,(self.x,self.target,self.old,self.u,self.adv))
        mu=self.net.actor(x)
        logratio=self.net.logprob(mu,actions)-old
        ratio=logratio.exp()
        clip=plan["clip"]
        ploss=-torch.minimum(ratio*adv,ratio.clamp(1.-clip,1.+clip)*adv).mean()
        value=self.net.value(x)
        vloss=(y-value).square().mean()
        loss=ploss+vloss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            stats=torch.stack([ploss,vloss,((ratio-1)-logratio).mean(),
                ((ratio-1.).abs()>clip).float().mean(),(self.net.stdlog+.5*(SQ+1.)).sum(),
                self.net.stdlog.abs().max(),loss])
            self.diagnostics[:5].add_(stats[:5]/U)
            self.diagnostics[5:].copy_(torch.maximum(self.diagnostics[5:],stats[5:].abs()))

    def update(self):
        n=U
        self.collect()
        if self.graph is None:
            for _ in range(3):
                self.minibatch()
            start_counter(self.opt)
            n-=3
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                self.minibatch()
        for _ in range(n):
            self.graph.replay()

    def report(self,k):
        assert self.pos.item()==U
        raw=self.totals.tolist()
        diag=self.diagnostics.tolist()
        assert all(math.isfinite(v) for v in raw+diag)
        self.totals.zero_()
        self.diagnostics.zero_()
        return dict(sums=raw,logs=[x/k if i<5 else x for i,x in enumerate(diag)],**self.w.check())


@torch.no_grad()
def evaluate(w,model,idx):
    w.reset(plan["frictions"][idx],plan["seed_measure"]+idx)
    keep=plan["holdout_episodes"]
    alive=torch.ones(N,dtype=torch.bool,device=D)
    out=torch.zeros((N,5),device=D)
    for k in range(1000):
        if k%32==0:
            q,v=w.noise(32)
        a=model.actor(w.sim.observe())
        _,done,returns=w.tick(a,q[k%32],v[k%32])
        out.add_(returns*alive[:,None])
        alive.logical_and_(~done)
        if k%32==31 and not alive[:keep].any().item():
            break
    assert not alive[:keep].any().item()
    checks=w.check()
    assert torch.isfinite(out).all().item()
    return dict(stage=idx+1,episode_returns=out[:keep,0].tolist(),means=out[:keep].mean(0).tolist(),**checks)
