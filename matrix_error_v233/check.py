"""Retain the entire small synthetic reference to test the spectral error bound."""
import copy
import torch
from torch import nn
from optimizer import (ErrorMetric,SplitMetric,innovation_error,residual_bound,
                       constrained,sketch,factors,update_strength)

torch.set_num_threads(1)
torch.manual_seed(477)
worst = 0.
actual = 0.
for m,n in [(6,16),(17,8),(22,20),(1,8)]:
    eye = lambda j: torch.eye(j,dtype=torch.double)
    left,right = None,None
    full_l,full_r = eye(m)*0,eye(n)*0
    delta = 0.
    for t in range(6):
        d,r = torch.randn(2,m,n,dtype=torch.double)
        a,b,_ = sketch(d,.35*r,2,previous=(left,right))
        u,v,_ = sketch(d,.35*r,2)
        full_l += u.double()@u.double().T
        full_r += v.double()@v.double().T
        if left is not None:
            delta += innovation_error(left,u,a)+innovation_error(right,v,b)
        left,right = a,b
        cur_l,cur_r = a.double()@a.double().T,b.double()@b.double().T
        error = torch.linalg.matrix_norm(full_l-cur_l,2)+torch.linalg.matrix_norm(full_r-cur_r,2)
        assert error<=delta+1.e-10
        weight = update_strength(128.,delta,.5)
        assert delta*weight <= .5+1.e-10
        core = factors(a,b,weight,d)
        h = eye(m*n)+weight*(torch.kron(full_l,eye(n))+torch.kron(eye(m),full_r))
        for progress in [0.,.6,1.]:
            p,g = torch.randn(2,m,n,dtype=torch.double)
            est,_,dual,rhs = constrained(p,g,core,progress)
            y = torch.linalg.solve(h,p.flatten()).view_as(p)
            z = torch.linalg.solve(h,g.flatten()).view_as(g)
            truth = y-z*(((g*y).sum()-rhs).clamp_min(0.)/(g*z).sum())
            for candidate in [est,est+g,est-g,est.float().double()]:
                bound = residual_bound(candidate,p,g,a.double(),b.double(),weight,delta,dual,rhs)[0]
                gap = (truth-candidate).norm()
                assert gap<=bound+1.e-10
            v = residual_bound(est,p,g,a.double(),b.double(),weight,delta,dual,rhs)[0]
            actual = max(actual,float((truth-est).norm()/p.norm()))
            worst = max(worst,float(v/p.norm()))

net = nn.Sequential(nn.Linear(16,12),nn.ReLU(),nn.Linear(12,9))
old = copy.deepcopy(net)
opt = ErrorMetric(net.parameters(),span=2,rank=2)
ref = SplitMetric(old.parameters(),span=2,rank=2)
for t in range(5):
    for k in range(15):
        x = torch.randn(12,16)
        for a,rule in [(net,opt),(old,ref)]:
            rule.zero_grad()
            a(x).square().mean().backward()
            rule.step()
        if t<2:
            assert all(torch.equal(a,b) for a,b in zip(net.parameters(),old.parameters(),strict=True))
        if k==5:
            alt = ErrorMetric(net.parameters())
            alt.load_state_dict(copy.deepcopy(opt.state_dict()))
            opt = alt
    stats = opt.finish_task()
    ref.finish_task()
    assert stats["steps"]==15 and stats["peaks"]["bound"]<=.501
    assert all(set(s)<={"score","left","right","previous","errors"} for s in opt.state.values())
print("Dense synthetic max relative error and bound:",actual,worst,"paired prefix and restart OK")
