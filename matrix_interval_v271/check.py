"""Compare switched active sets, the conic ball, and actual storage to dense problems."""
import torch
from torch import nn
from copy import deepcopy
from optimizer import IntervalMetric,SplitMetric,interval,envelope,candidate,decide,factors

torch.manual_seed(228431)
torch.set_num_threads(1)


def dense(m,p,g):
    u,v = torch.linalg.solve(m,torch.stack([p.flatten(),g.flatten()],dim=1)).T
    raw = u.reshape_as(p)
    test = (raw*g).sum()
    return raw-v.reshape_as(p)*(test.clamp_min(0.)/(g.flatten()@v).clamp_min(1.e-30)),test>0


def kron(l,r):
    return torch.kron(l.contiguous(),torch.eye(len(r)))+torch.kron(torch.eye(len(l)),r.contiguous())


def scatter(n,k):
    q = torch.randn(n,k,dtype=torch.double)
    return q@q.T


def ell(x,m):
    return (x.flatten()@m@x.flatten()).clamp_min(0.).sqrt()


switch = [0]*4
maxball = maxviolation = maxperturb = worst = 0.
for index in range(720):
    m,n = 3+index%4,4+index%3
    k = 2
    g,p,w = torch.randn(3,m,n,dtype=torch.double)
    if index%17==0:
        g.zero_()
    if index%19==0:
        p.zero_()
    a,h = (torch.linalg.qr(torch.randn(j,k,dtype=g.dtype)).Q*torch.rand(k) for j in (m,n))
    l = 10.**((index%9-4)/2.)
    eta = 10.**((index%13-6)/2.)
    inc = kron(scatter(m,2),scatter(n,3))
    b = .99
    inc *= eta/torch.linalg.eigvalsh(inc)[-1]
    alpha = eta/(eta+b)
    ident = torch.eye(m*n,dtype=g.dtype)
    q = b*ident+l*kron(a@a.T,h@h.T)
    full = q+inc
    ref,active = dense(q,p,g)
    target,active2 = dense(full,p,g)
    switch[2*int(active)+int(active2)]+=1
    err = ell(target-(1.-.5*alpha)*ref,q)-.5*alpha*ell(ref,q)
    maxball=max(maxball,float(err))
    y,_,nu = candidate(p,g,factors(a,h,l/b,g),b)
    step,stats = decide(w,p,g,y,nu,a,h,l,b,alpha,.5)
    actual = ((w+step)-w-target).norm()
    maxviolation=max(maxviolation,float(actual-stats[10]*p.norm()))
    worst = max(worst,float(stats[10]))
    # Imperfect solve tests both the infeasible correction and stationarity term.
    noise = torch.randn_like(y)*(.004 if p.norm() else 0.)
    z,v = decide(w,p,g,y+noise,nu,a,h,l,b,alpha,.5)
    maxperturb=max(maxperturb,float(((w+z)-w-target).norm()-v[10]*p.norm()))
assert min(switch)>0 and max(maxball,maxviolation,maxperturb)<1.e-10 and worst<.51
print("active sets, ball, written, perturbed, max bound",switch,maxball,maxviolation,maxperturb,worst)

for n in (2,4,17,35):
    for k in (1,2,4):
        u,v,a = torch.randn(3,n,k)
        lo,hi = interval(u,v,a)
        e = torch.linalg.eigvalsh(u.double()@u.double().T+v.double()@v.double().T-a.double()@a.double().T)
        assert float(e[0])>=-lo-1.e-11 and float(e[-1])<=hi+1.e-11
assert envelope(128.,0.,0.)==(1.,0.)
a = nn.Sequential(nn.Linear(16,28),nn.GELU(),nn.Linear(28,12))
b = deepcopy(a)
o = IntervalMetric(a.parameters(),span=4)
orig = SplitMetric(b.parameters(),span=4)
for j in range(5):
    for i in range(33):
        x,y = torch.randn(10,16),torch.randint(12,(10,))
        for model,opt in ((a,o),(b,orig)):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x),y).backward()
            opt.step()
        if j<2:
            assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters(),strict=True))
        if i==10:
            new = IntervalMetric(a.parameters())
            new.load_state_dict(deepcopy(o.state_dict()))
            o = new
    info = o.finish_task()
    orig.finish_task()
    for line in info["interval"]:
        assert line[-2]<.501 and line[-1]<.001
        assert (line[8]==0.)==(j<2)
print("signed residuals, 165 updates, 5 restores, first two stages exact")
