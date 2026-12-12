"""Product-level tests, including a non-orthogonal change of factor coordinates."""
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_control.bilinear import (Bilinear,measure,transport,gradients)


def test_product():
    torch.manual_seed(246811)
    rand=lambda *shape:torch.randn(72,*shape,dtype=torch.float64)
    orth=lambda a:torch.linalg.qr(a,mode="reduced")[0]
    norm=lambda z:torch.linalg.matrix_norm(z,ord="fro")
    b0,a0=rand(18,3),rand(3,14)
    u=orth(torch.cat((a0.mT,rand(14,3)),2))
    v=orth(torch.cat((b0,rand(18,5)),2))
    b,a=b0+rand(18,3)*.9,a0+rand(3,14)*.9
    ib,ia=torch.linalg.pinv(b0),torch.linalg.pinv(a0)
    orig=b0@a0
    cand=b@a
    ob=b0@ib
    oa=ia@a0
    def compute(b1,a1):
        ap,bp,t=transport(a1,b1,a0,b0,ia,ib,u,v,"coupled")
        return bp@ap,t
    final,t=compute(b,a)
    x=ob@cand@(torch.eye(14)-u@u.mT)
    y=(torch.eye(18)-v@v.mT)@cand@oa
    completed=y@torch.linalg.pinv(orig)@x
    direct=orig+t[:,None,None]*(x+y)+t[:,None,None].square()*completed
    torch.testing.assert_close(final,direct,rtol=1e-9,atol=1e-10)
    assert torch.all(norm(final-orig)<=norm(cand-orig)+1e-9)
    assert norm(v.mT@(final-orig)@u).max()<1.e-9
    assert torch.linalg.matrix_rank(final).max()==3
    gauge=orth(rand(3,3))@torch.diag(torch.tensor([.2,1.,5.],dtype=torch.float64))
    alt,ts=compute(b@gauge,torch.linalg.solve(gauge,a))
    torch.testing.assert_close(alt,final,rtol=1e-9,atol=1e-10)
    assert (ts-t).abs().max()<1.e-10
    # A pair of individually well-aligned factors whose product update violates
    # the radius before the common correction. The exact cap must bind.
    bx=30.*(torch.eye(18)-v@v.mT)@b
    ax=30.*a@(torch.eye(14)-u@u.mT)
    bp=b0*.1+bx
    ap=a0*40+ax*.01
    made,cap=compute(bp,ap)
    active=cap<.99999
    assert active.any()
    assert (norm(made-orig)[active]-norm(bp@ap-orig)[active]).abs().max()<1e-7
    print("72 direct completions and gauge changes",float((final-direct).abs().max()),
          "radius active",int(active.sum()))


class Product(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Parameter(torch.randn(3,25)*.2)
        self.b=nn.Parameter(torch.randn(18,3)*.05)
    def forward(self,x):
        return x@self.a.T@self.b.T


def training(factored,mode):
    torch.manual_seed(3401)
    if factored:
        model=nn.Sequential(Product(),nn.Tanh(),nn.Linear(18,8))
    else:
        model=nn.Sequential(nn.Linear(25,18),nn.Tanh(),nn.Linear(18,8))
    layers=(model[0],)
    opt=torch.optim.Adam(model.parameters(),.002)
    matrix=lambda: (model[0].b@model[0].a if factored else model[0].weight).detach().clone()
    control=Bilinear(layers,width=3,mode=mode)
    boundaries=[]
    audits=[]
    for k in range(4):
        control.start()
        x=torch.randn(22,25)
        labels=torch.arange(22)%8
        closure=lambda:measure(model(x),labels,mode=="ce")
        for _ in range(4):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x),labels).backward()
            opt.step()
            value=control.commit(True)
            if k:
                assert value["leakage"]<5e-4 and value["radius"]<=1.0005,value
                audits.append(value)
            for w0,u,v in boundaries:
                assert (v.T@(matrix()-w0)@u).norm()<1.e-5
        if factored:
            m=matrix().requires_grad_()
            loss=measure(model[2](model[1](x@m.T)),labels,mode=="ce")
            expected=torch.autograd.grad(loss,m)[0]
            actual=list(gradients(layers,closure,True))[0]
            torch.testing.assert_close(expected,actual)
        saved=[p.detach().clone() for p in model.parameters()]
        control.finish(closure,k+55)
        assert all(torch.equal(a,b) for a,b in zip(saved,model.parameters()))
        boundaries.append((matrix(),control.history[0].u,control.history[0].v))
    return audits


if __name__=="__main__":
    torch.set_num_threads(1)
    test_product()
    values=[]
    for factored in (True,False):
        for mode in ("coupled","factor","random","input","ce"):
            if mode=="factor" and not factored:
                continue
            values.extend(training(factored,mode))
    print("writes",len(values),"old residual",max(r["leakage"] for r in values),
          "largest radius",max(r["radius"] for r in values))
