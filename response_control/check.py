"""Self-contained numerical tests. Run as a script from anywhere in the checkout."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from response_control import Window
from response_control.solver import solve


def check_dual():
    rng = np.random.default_rng(403951)
    rng2 = np.random.default_rng(925511)
    worst_gap, worst_error = 0.,0.
    for i in range(120):
        dim,n = int(rng.integers(2,13)),int(rng.integers(1,11))
        h = rng.normal(size=(n,dim))
        g = rng.normal(size=dim)
        g /= np.linalg.norm(g)
        h /= np.linalg.norm(h,axis=1)[:,None]
        if i%5==0:
            h[-1] = h[0]
        if i%7==0:
            h[0] = g
        if i%11==0:
            h[-1] = -h[0]
        e = rng.uniform(0,.25 if i%4 else 2,size=n) if i%3 else np.zeros(n)
        p = h-np.outer(h@g,g)
        b = rng.normal(size=n)
        if i%6==0:
            b.fill(1.)
        length = 10.**rng.uniform(-2,1)
        result = solve(p@p.T,b,e,length)
        u = -p.T@result.weights
        peak = b.max(initial=0.)
        assert np.linalg.norm(u)<=min(peak,length)/2+1.e-7
        assert abs(u@g)<1.e-10 and np.all(result.weights>=0)
        assert np.max(b+h@u+e*np.linalg.norm(u),initial=0.)<=result.bound+1.e-7
        assert result.bound<=peak+1.e-7
        if peak==0.:
            continue
        # Independent primal optimization directly in parameter coordinates.
        # Represent ||u|| <= a as an additional scalar constraint.
        target = b/peak
        def constraints(x):
            return np.r_[x[-1]-target-h@x[:-2]-x[-2]*e,x[-2]-np.linalg.norm(x[:-2])]
        def jac(x):
            v=x[:-2]
            return np.vstack([np.column_stack([-h,-e,np.ones(n)]),
                              np.r_[-v/max(1.e-14,np.linalg.norm(v)),1.,0.]])
        x0 = np.r_[rng2.normal(size=dim)*.005,.05,1.2]
        eq = dict(type="eq",fun=lambda x:g@x[:-2],jac=lambda x:np.r_[g,0.,0.])
        feasible = dict(type="ineq",fun=constraints,jac=jac)
        ref = minimize(lambda x:.5*(x[:-2]@x[:-2]+x[-1]**2),x0,
                       jac=lambda x:np.r_[x[:-2],0.,x[-1]],method="SLSQP",
                       constraints=[eq,feasible],bounds=[(None,None)]*dim+[(0.,None),(0.,None)],
                       options=dict(ftol=1.e-12,maxiter=1000))
        unit = min(peak,length)
        objective = .5*(result.radius**2+result.residual**2)/unit**2
        assert constraints(ref.x).min()>-1.e-7 and abs(eq["fun"](ref.x))<1.e-7
        assert abs(ref.fun-objective)<3.e-6,(i,ref.message,ref.fun,objective)
        worst_gap=max(worst_gap,result.gap)
        worst_error=max(worst_error,abs(ref.fun-objective))
    q=solve([[1.]],[1.],[0.],1.)
    assert q.radius==.5 and q.residual==.5
    assert solve([[1.]],[1.],[1.],1.).radius==0.
    print("120 projected dual cases, worst dual gap and independent primal error",worst_gap,worst_error)


def check_envelope():
    rng=torch.Generator().manual_seed(43178)
    x=nn.Parameter(torch.zeros(1271))
    policy=Window([x],capacity=5)
    exact=[]
    worst=0.
    for t in range(11):
        q=torch.randn(x.shape,generator=rng)
        q/=q.norm()
        policy.remember(lambda:x@q)
        exact=(exact+[(q,x.detach().clone())])[-5:]
        assert len(policy.rows)==len(exact)
        for _ in range(4):
            policy.begin()
            x.detach().add_(torch.randn(x.shape,generator=rng)*.01)
            p=torch.randn(x.shape,generator=rng)
            log=policy.commit(lambda:x@p)
            assert abs(log["current_linear"])<1.e-5 and log["relative_norm"]<=.50001
            assert log["after"]<=log["before"] and log["bound_violation"]<1.e-5
            for h,(q,z) in zip(policy.rows,exact):
                delta=x.detach()-z
                err=abs(h.signed-float(delta@h.vector()))
                worst=max(worst,err)
                assert abs(float(q@delta)-h.signed)<=h.path*h.error+1.e-6
                assert float(q@delta)<=log["after"]+1.e-6
    assert worst<1.e-6
    restored=Window([x],capacity=5)
    restored.load_state_dict(policy.state_dict())
    assert np.array_equal(restored.gram,policy.gram)
    assert [h.signed for h in restored.rows]==[h.signed for h in policy.rows]
    print("44 window updates including capacity rollover, max tracking error",worst)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Linear(6,6).requires_grad_(False)
        self.a=nn.Linear(6,2,bias=False)
        self.b=nn.Linear(2,6,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+self.b(self.a(x))


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(17,6).requires_grad_(False)
        self.q,self.v=Adapter(),Adapter()
        self.out=nn.Linear(6,17,bias=False).requires_grad_(False)
        self.out.weight=self.emb.weight
    def forward(self,x):
        key=self.emb(x)
        y=F.scaled_dot_product_attention(self.q(key),key,self.v(key),is_causal=True)
        return self.out(y[:,-1])


def check_models():
    torch.manual_seed(6946)
    for net,x in ((nn.Sequential(nn.Conv2d(3,6,3),nn.Tanh(),nn.Flatten(),
                                nn.Linear(216,17)),torch.randn(8,3,8,8)),
                  (Causal(),torch.randint(17,(8,5)))):
        params=[p for p in net.parameters() if p.requires_grad]
        frozen=[(p,p.detach().clone()) for p in net.parameters() if not p.requires_grad]
        ctl=Window(net.parameters())
        optim=torch.optim.AdamW(params,lr=.01)
        ctl.remember(lambda:F.cross_entropy(net(x),torch.ones(len(x),dtype=torch.long)))
        active=0
        for k in range(5):
            panel=lambda:F.cross_entropy(net(x),torch.full((len(x),),k+3))
            ctl.begin()
            optim.zero_grad()
            panel().backward()
            optim.step()
            grads=[p.grad.detach().clone() for p in params]
            moments=[optim.state[p]["exp_avg"].detach().clone() for p in params]
            report=ctl.commit(panel)
            active+=report["fraction"]>0
            assert all(torch.equal(p.grad,g) and torch.equal(optim.state[p]["exp_avg"],m)
                       for p,g,m in zip(params,grads,moments))
            assert all(torch.equal(p,t) for p,t in frozen)
        assert active
        print("writable scalars, active corrections, retained bytes",sum(p.numel() for p in params),active,ctl.memory_bytes)


def check_guard():
    x=nn.Parameter(torch.zeros(2))
    ctl=Window([x])
    ctl.remember(lambda:x[0])
    ctl.begin()
    x.detach()[0]=1.
    report=ctl.commit(lambda:x[1]+10*(x[0]-1.)**2)
    assert report["attempts"]==2 and report["fraction"]==0 and x[0].item()==1.
    ctl.begin()
    x.detach()[0]=2.
    def interrupted():
        if not torch.is_grad_enabled():
            raise LookupError("simulated closure error")
        return x[1]
    try:
        ctl.commit(interrupted)
    except LookupError:
        pass
    else:
        raise AssertionError
    assert x[0]==2. and len(ctl.rows)==1 and ctl.rows[0].signed==1.
    report=ctl.commit(lambda:x[1])
    assert report["fraction"]==1 and abs(x[0].item()-1.5)<1.e-7
    print("finite loss guard and transactional failure recovery OK")


if __name__=="__main__":
    torch.set_num_threads(1)
    check_dual()
    check_envelope()
    check_models()
    check_guard()
