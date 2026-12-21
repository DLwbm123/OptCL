"""Check joint direction by an independent constrained solve and training parity."""
import math
from copy import deepcopy
import torch
import numpy as np
from scipy.optimize import minimize
from optimizer import JointDirection, RowDual, robust, coupled, record

torch.manual_seed(77182)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
errs=[]
for n in (1,3,8,31):
    for j in range(25):
        g=torch.randn(n)
        P=torch.randn(2,n)/math.sqrt(n)
        if j%3==0:
            g.zero_()
        if j%5==0:
            P[0]=P[1]
        if j%7==0:
            P[0]=-P[1]
        x,t,cert=robust(P,g)
        A=np.column_stack([P.numpy(),-np.ones(2)])
        cons=[dict(type="ineq",fun=lambda z:A@z,jac=lambda z:A)]
        if g.norm()>0.:
            normal=np.r_[g.numpy(),0.]
            cons.append(dict(type="eq",fun=lambda z:normal@z,jac=lambda z:normal))
        res=minimize(lambda z:.5*(z[:-1]@z[:-1])-z[-1],
                     np.zeros(n+1),jac=lambda z:np.r_[z[:-1],-1.],
                     constraints=cons,method="SLSQP",options={"ftol":1.e-13})
        assert res.success, res.message
        err=float((x-torch.as_tensor(res.x[:-1])).norm())
        assert err<5.e-7 and abs(x@g)<1.e-11 and cert<1.e-6
        errs.append(err)
        w,G,d=[torch.randn(6,n) for _ in range(3)]
        d=d-G*((d*G).sum().clamp_min(0.)/G.square().sum())
        y,stats=coupled(w,G,d,P/P.norm(dim=1,keepdim=True).clamp_min(1.),w.new_tensor(.2),.0005)
        assert stats[1] and ((y-d)-(y-d).mean(0)).norm()<1.e-10
        assert abs(((y-d)*G).sum())<1.e-10
        assert torch.equal(coupled(w,G,d,P,w.new_tensor(.2),1.e-12)[0],d)
print("100 constrained systems, max discrepancy",max(errs))

s=dict(audit=torch.zeros(1),joint=torch.zeros(2,12),
       energy_joint=torch.zeros(2),weight=torch.zeros(2))
v=[[],[]]
for i in range(16):
    g=torch.randn(6,12)
    b=torch.randn(6)
    s["audit"].fill_(i)
    mix,conf=record(s,g,b)
    val=(g.T@b)/(b.norm()*g.norm())
    v[i%2].append(val)
    for j in range(2):
        pairs=[(x,y) for l,x in enumerate(v[j]) for y in v[j][:l]]
        if pairs:
            ref=sum(x@y for x,y in pairs)/sum(x.norm()*y.norm() for x,y in pairs)
            assert abs(float(ref.clamp_min(0.).sqrt())-float(conf[j]))<1.e-10
        else:
            assert not conf[j]

count,turned=0,0
for dtype in (torch.float32,torch.float64):
    for action in ("positive","negative","absent","ambiguous","disabled","locked","missing"):
        torch.manual_seed(441)
        n=48
        net=torch.nn.Linear(n,7,bias=action!="absent",dtype=dtype)
        if action=="ambiguous":
            net.register_parameter("unused",torch.nn.Parameter(torch.zeros(7,dtype=dtype)))
        ref=deepcopy(net)
        opts=dict(condition=action=="locked")
        direction=0 if action=="disabled" else -1 if action=="negative" else 1
        op=JointDirection(net.parameters(),orientation=direction,**opts)
        base=RowDual(ref.parameters(),**opts)
        live=action in ("positive","negative")
        for t in range(25):
            x=torch.randn(13,n,dtype=dtype)+1.
            y=torch.randint(7,(len(x),))
            for model,optimizer in ((net,op),(ref,base)):
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(x),y).backward()
                if action=="missing":
                    model.bias.grad=None
                optimizer.step()
            if not live or t<=2:
                assert torch.equal(net.weight,ref.weight)
            if t==7:
                restored=JointDirection(net.parameters())
                restored.load_state_dict(deepcopy(op.state_dict()))
                op=restored
            count+=1
        r=op.finish_task()
        z=base.finish_task()
        assert r["history_bytes"]==z["history_bytes"]
        assert all("joint" not in a and "gauge" not in a for a in op.state.values())
        if live:
            d,=r["gauge"]
            assert d[3]==d[4]==25 and d[5]>0
            turned+=int(d[5])
        elif action!="missing":
            assert not r["gauge"]
print(count,"training steps, 14 reloads, nontrivial corrections",turned)
