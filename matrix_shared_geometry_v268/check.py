"""Validate a dense oracle, transfer across parameter replacements and resuming."""
from copy import deepcopy
import torch
from torch import nn
from optimizer import SharedMetric, AdaptiveMetric, accumulate, prepare, rotate

torch.manual_seed(77621)
torch.set_num_threads(1)
peak = 0.
gap = 0.
steps = 0
damped = 0
for n,m,k in ((25,6,4),(5,8,4),(18,3,24),(30,10,16)):
    c = torch.zeros(n,n,dtype=torch.double)
    prior = None
    for t in range(20):
        x = torch.randn(m,n,dtype=c.dtype)
        x -= x.mean(0,keepdim=True)
        if t%4==0:
            x[:,1:] = x[:,:1]
        mass = (t+1)/20.
        c.add_(mass*(x.T@x)/x.square().sum())
        b,delta = prior = accumulate(prior,x,mass,k)
        error = torch.linalg.eigvalsh(c-b@b.T)
        assert float(error.min())>-1.e-11 and float(error.max())<delta+1.e-11
        data,gamma,bound = prepare(prior,16.,.25,x.device)
        damped += int(gamma<16.)
        z = torch.randn(m,n,dtype=c.dtype)
        z -= z.mean(0,keepdim=True)
        y,a = rotate(z,*data)
        def reference(cov):
            h = torch.linalg.solve(torch.eye(n)+gamma*cov,z.T).T
            return h*z.norm()/h.norm()
        local = reference(b@b.T+.5*delta*torch.eye(n,dtype=c.dtype))
        ideal = reference(c)
        peak = max(peak,float((y-local).norm()/z.norm()))
        diff = float((y-ideal).norm()/z.norm())
        gap = max(gap,diff)
        assert a[1]==1 and a[-1]<1.e-11 and float(y.mean(0).norm())<1.e-11
        assert diff<=bound+1.e-11 and bound<=.25000001
        assert not rotate(z*0.,*data)[0].count_nonzero()
        bad = (data[0],data[1]+1.,*data[2:])
        bad_z,events = rotate(z,*bad)
        assert torch.equal(z,bad_z) and not events[1]
        steps += 1
assert peak<1.e-11 and 0<damped<steps
print("dense cases, maximum residual vs local, observed gap to ideal, limited",steps,peak,gap,damped)

for strength in (0.,16.):
    make = SharedMetric.factory()
    a = nn.Sequential(nn.Linear(15,28),nn.GELU(),nn.Linear(28,18),nn.GELU())
    with torch.no_grad():
        for p in a.parameters():
            if p.ndim>=2:
                p.copy_(torch.randn(p.size(0),2)@torch.randn(2,p.size(1))*.05)
    b = deepcopy(a)
    pa,pb = {},{}
    for t in range(4):
        left = nn.Linear(18,6)
        right = deepcopy(left)
        params = [*a.parameters(),*left.parameters()]
        alt = [*b.parameters(),*right.parameters()]
        opt = make(params,prior=80,span=3,strength=strength,capacity=7)
        # Independent continuation of the same history, no shared storage.
        if t and strength:
            twin = SharedMetric(alt,prior=80,span=3,strength=strength,capacity=7)
            twin.param_groups[0]["bank"] = deepcopy(saved)
        else:
            twin = AdaptiveMetric(alt,prior=80,span=3)
        opt.state.update(pa)
        twin.state.update(pb)
        for i in range(23):
            x = torch.randn(10,15)
            y = torch.randint(6,(10,))
            for model,layer,o in ((a,left,opt),(b,right,twin)):
                o.zero_grad()
                nn.functional.cross_entropy(layer(model(x)),y).backward()
                o.step()
            assert all(torch.equal(p,q) for p,q in zip(params,alt,strict=True))
            if i==9:
                checkpoint = deepcopy(opt.state_dict())
                opt = make(params)
                opt.load_state_dict(checkpoint)
        info = opt.finish_task()
        twin.finish_task()
        saved = deepcopy(opt.param_groups[0]["bank"])
        assert len(info["rotation"])==int(strength>0. and t>0)
        assert info["group_shapes"]==int(strength>0.)
        if t and strength:
            assert info["rotation"][0][5]>0.
            assert info["rotation"][0][3:5]==[23.,23.]
        pa = {p:opt.state[p] for p in a.parameters()}
        pb = {p:twin.state[p] for p in b.parameters()}
        assert all("total" not in s for s in opt.state.values())
    assert not SharedMetric.factory()(params).param_groups[0]["bank"]
print("184 matched steps with 8 restores across changing parameter sets")
