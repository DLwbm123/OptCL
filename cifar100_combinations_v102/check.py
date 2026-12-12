"""Independent artificial-stream checks for expansion, reservoir order and Fisher state."""
import random
import torch
from torch import nn
from torch.nn import functional as F
from state import Reservoir,Diagonal

torch.manual_seed(93246)
torch.set_num_threads(1)
rng=random.Random(9876)
r=Reservoir(9876,32,7,.1,.5,1.)
ind=[]
count=0
model=nn.Linear(4,30)
for t in range(3):
    size=10*t+10
    for i in range(25):
        x=torch.randn(23,4)
        z=torch.randn(23,size)
        y=torch.arange(len(x))%10+t*10
        if t:
            ids=rng.sample(range(32),7)
            got=r.loss(model)
            expected=[]
            for k in ids:
                a,b,c=ind[k]
                f=model(a[None])
                expected.append(.1*F.mse_loss(f[0,:len(c)],c)+.5*F.cross_entropy(f,b[None]))
            ref=torch.stack(expected).mean()
            torch.testing.assert_close(got,ref)
            for u,v in zip(torch.autograd.grad(got,tuple(model.parameters())),
                           torch.autograd.grad(ref,tuple(model.parameters()))):
                torch.testing.assert_close(u,v)
        r.observe(x,y,z)
        for a,b,c in zip(x,y,z):
            count+=1
            if len(ind)<32:
                ind.append((a,b,c))
            else:
                k=rng.randrange(count)
                if k<32:
                    ind[k]=(a,b,c)
        for k,(a,b,c) in enumerate(ind):
            assert torch.equal(a,r.data[0][k]) and torch.equal(b,r.data[1][k])
            assert torch.equal(c,r.data[2][k,:len(c)]) and r.data[3][k]==len(c)
print("growth, replay CE and logit mask gradients OK",r.total,r.draws)


class Test(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Linear(4,7)
        self.fc=nn.Linear(7,10)
    def forward(self,x):
        return self.fc(self.body(x))


m=Test()
diag=Diagonal(5000.,24,"online")
expected={n:torch.zeros_like(p) for n,p in m.body.named_parameters()}
for t in range(2):
    if t:
        head=m.fc
        m.fc=nn.Linear(7,20)
        with torch.no_grad():
            m.fc.weight[:10].copy_(head.weight)
            m.fc.bias[:10].copy_(head.bias)
    pairs=[(torch.randn(8,4),torch.randint(10,(8,))+t*10) for _ in range(3)]
    for a,b in pairs:
        loss=F.cross_entropy(m(a)[:,10*t:],b-10*t)
        for (n,p),g in zip(m.body.named_parameters(),torch.autograd.grad(loss,tuple(m.body.parameters()))):
            expected[n]+=g.square()/3
    diag.consolidate(m,pairs,torch.arange(20),10*t)
    assert diag.penalty(m)==0.
    with torch.no_grad():
        m.body.weight.add_(.01)
    torch.testing.assert_close(diag.penalty(m),.25*expected["weight"].sum())
    for n,p in expected.items():
        torch.testing.assert_close(diag.fisher["body."+n],p)
print("online diagonal after two tasks, empirical scaling and penalty OK")
