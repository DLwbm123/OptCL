"""Reference hull bounds and optimizer-only tests. No training files."""
from copy import deepcopy
import torch
from torch import nn
import numpy as np
from scipy.optimize import minimize
from optimizer import MomentStep,RowDual,unit,signed_hull,choose

torch.set_num_threads(1)
torch.manual_seed(891148)
worst=primal_peak=0.
positive=0
for n in (1,2,4,11,32):
    for it in range(32):
        x=unit(torch.randn(4,n,dtype=torch.double))
        if it%5==0:
            x[1]=x[0]
        if it%6==0:
            x[3]=-x[0]
        if it%7==0:
            x[2]=unit(x[1]+1.e-6*x[2])
        d,lo,hi,bound=signed_hull(x)
        h=(x@x.T).numpy()
        res=minimize(lambda p:p@h@p,np.full(4,.25),jac=lambda p:2.*(h@p),method="SLSQP",
                     bounds=[(0.,1.)]*4,
                     constraints=[dict(type="eq",fun=lambda p:p.sum()-1.,jac=lambda p:np.ones(4))],
                     options=dict(ftol=1.e-13,maxiter=250))
        assert res.success
        worst=max(worst,abs(float(hi.square())-res.fun))
        # On nearly repeated rows SLSQP can stop on the dual face before
        # resolving its small slope. Check an independently formulated primal.
        b=x.numpy()
        def region(z):
            return np.r_[1.-z[:-1]@z[:-1],b@z[:-1]-z[-1]]
        def jac(z):
            return np.vstack((np.r_[-2.*z[:-1],0.],np.c_[b,-np.ones(4)]))
        alt=minimize(lambda z:-z[-1],np.zeros(n+1),jac=lambda z:np.r_[np.zeros(n),-1.],
                     method="SLSQP",constraints=[dict(type="ineq",fun=region,jac=jac)],
                     options=dict(ftol=1.e-12,maxiter=250))
        primal_peak=max(primal_peak,abs(float(hi)+alt.fun))
        assert np.min(region(alt.x))>=-1.e-9 and abs(float(hi)+alt.fun)<1.e-9
        assert float(hi.square())-res.fun<1.e-9
        if hi>1.e-5:
            assert hi-lo<1.e-8
            positive+=1
print("hull objectives, positive cases, dual discrepancy, primal discrepancy",160,positive,worst,primal_peak)
w=torch.randn(5,11)
v=unit(torch.randn(11,dtype=torch.double))
for u,past in [(torch.stack([v,v]),torch.stack([v,v])),
               (torch.stack([v,-v]),torch.stack([v,v]))]:
    out,stats=choose(w,u,past,v.new_ones(()),1,.0005)
    assert torch.equal(out,w) and stats[1]==0.
print("no strict separation, no write")

steps=reloads=moved=0
max_change=0.
for dtype in (torch.float32,torch.float64):
    for scenario in ("usual","missing","ambiguous","zero","missing_grad"):
        factory=MomentStep.factory()
        for phase in range(3):
            def layer():
                return nn.Linear(128,7,bias=scenario!="missing",dtype=dtype)
            net=layer()
            params=list(net.parameters())
            if scenario=="ambiguous":
                params.append(nn.Parameter(torch.zeros(7,dtype=dtype)))
            other=deepcopy(params)
            opt=factory(params,condition=False,prior=0.)
            ref=RowDual(other,condition=False,prior=0.)
            if phase==0:
                assert not opt.param_groups[0]["moments"]
            v=torch.zeros(128,dtype=dtype)
            v[phase]=1.
            for i in range(29):
                b=torch.randn(7,dtype=dtype)
                b-=b.mean()
                g=b[:,None]*v
                if scenario=="zero":
                    b.zero_()
                    g.zero_()
                for k,(x,y) in enumerate(zip(params,other,strict=True)):
                    x.grad=y.grad=g if k==0 else (None if scenario=="missing_grad" else b)
                opt.step()
                ref.step()
                assert all(torch.equal(x,y) for x,y in zip(params,other,strict=True))
                if i==11:
                    state=deepcopy(opt.state_dict())
                    opt=factory(params,condition=False,prior=0.)
                    opt.load_state_dict(state)
                    reloads+=1
                steps+=1
            held=torch.randn(19,128,dtype=dtype)
            prediction=net(held).softmax(-1).detach()
            q=opt.finish_task()
            r=ref.finish_task()
            assert q["history_bytes"]==r["history_bytes"]+q["group_bytes"]
            max_change=max(max_change,float((net(held).softmax(-1).detach()-prediction).abs().max()))
            if scenario=="usual":
                assert q["group_bytes"]==16*128 and len(q["boundary"])==1
                record=dict(zip(q["boundary_fields"],q["boundary"][0],strict=True))
                if phase:
                    assert record["accepted"]==1 and record["moved"]>1.e-7
                    assert record["current_support"]>0. and record["past_support"]>0.
                    moved+=1
                    assert not torch.equal(params[0],other[0])
                    continue
            assert all(torch.equal(x,y) for x,y in zip(params,other,strict=True))
assert max_change<1.e-6 and moved==4
print("training steps, reloads, shifts, largest probability change",steps,reloads,moved,max_change)
