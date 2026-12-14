from pathlib import Path
from itertools import product
import json
import sys
import runpy
import torch
import numpy as np

here=Path(__file__).resolve().parent
prev=here.parent/"transfer_signed_v159b"
sys.path.insert(0,str(prev))
runpy.run_path(str(prev/"check.py"),run_name="__main__")
import joint
import signed
from direction import limits,score_arrays
from allocation import values
dev="cuda" if torch.cuda.is_available() else "cpu"


def integration():
    dtype=torch.double
    z=torch.tensor([[1.,1.],[1.,-1.]],device=dev,dtype=dtype)
    q=torch.tensor([[.5,.25],[-.2,.9],[0.,-.3],[.1,-.7]],device=dev,dtype=dtype,requires_grad=True)
    # A numerical integral independent of the interval intersection code.
    p=torch.linspace(-.99995,.99995,20000,device=dev,dtype=dtype)
    success=(q.detach()[:,None,None,:]+z[None,:,None,:]*p[None,None,:,None])>0
    real1=1.-success.all(-1).double().mean((1,2))
    real2=1.-success.double().mean(2).prod(-1).mean(1)
    a,b=joint.probabilities(q,q>0,z)
    torch.testing.assert_close(a,real1,atol=1.e-5,rtol=0.)
    torch.testing.assert_close(b,real2,atol=1.e-5,rtol=0.)
    assert not torch.allclose(a,b)
    assert (torch.autograd.grad(a.sum(),q)[0].sum(-1)<0).all()
    assert torch.autograd.gradcheck(lambda y:joint.probabilities(y,y>0,z),q)
    t=torch.tensor([[0.,1.],[0.,1.]],device=dev,dtype=dtype)
    w=t>0
    w[0,0]=True
    for v in joint.probabilities(t,w,z*0):
        torch.testing.assert_close(v,t.new_tensor([0.,1.]))
    d=torch.cat([z,z*0])
    whole=joint.probabilities(q,q>0,d,0)
    for k in range(4):
        one=q[k:k+1]
        direct=joint.probabilities(one,one>0,torch.cat([d[:k],d[k+1:]]))
        split=joint.probabilities(one,one>0,d,k)
        for j in (0,1):
            torch.testing.assert_close(direct[j],whole[j][k:k+1])
            torch.testing.assert_close(direct[j],split[j])
    teacher=(torch.tensor([1,3],device=dev),torch.softmax(torch.randn(9,2,device=dev),1))
    logits=torch.randn(9,5,device=dev,requires_grad=True)
    actual=joint.teacher_score(teacher,logits,0)
    torch.testing.assert_close(actual,signed.teacher_score(teacher,logits,0))
    gradient=torch.autograd.grad(actual.sum(),logits)[0]
    expected=logits.softmax(1).detach()
    expected[:,teacher[0]]-=teacher[1]
    torch.testing.assert_close(gradient,expected)


def solver():
    rng=np.random.default_rng(1651927)
    cfg=json.loads((here/"lock.json").read_text())["solver"]
    positive=0
    for j in range(48):
        n=3+j%5
        unit=rng.standard_normal((8,n,3))
        unit[:,:,0]=0.
        ok=rng.uniform(size=(n,3))>.2
        ok[:,0]=ok[0,1]=True
        ref=np.zeros(n,dtype=int)
        h=ref.copy()
        h[0]=1
        unit[[0,1,7],0,1]=1.
        displacement=rng.uniform(.01,.23,(n,1))*np.array([[0.,1.,-1.]])
        displacement[0,1]=1.
        e=displacement**2
        dist=(displacement-displacement[np.arange(n),h,None])**2
        sig=rng.standard_normal((2,n,3))
        if j==0:
            sig[1]=0.
        radius=(.25,.5)[j%2]
        action,proof=joint.common_search(unit,*sig,(ok,e,dist),ref,h,radius,cfg)
        u,mass,_=score_arrays(unit,sig[0],ok,dist,e,h)
        floors=limits(unit,mass,ref,h,radius)
        for k in (0,1):
            u[k],_=joint.centered(sig[k],ok,h)
        def objective(a):
            r=values(u,a)
            if any(r[k]<f-1.e-12 for k,f in floors.items()):
                return -np.inf
            return min(r[:2])
        best=max(objective(a) for a in product(*(np.flatnonzero(t) for t in ok)))
        assert abs(objective(action)-proof["lower"])<1.e-9
        assert -1.e-9<=proof["lower"]<=best+1.e-9 and best<=proof["upper"]+1.e-9
        positive+=int(proof["lower"]>1.e-8)
    assert positive>0
    return positive


if __name__=="__main__":
    integration()
    print("passed",dev,"paired amplitudes, gradients, exclusions, teacher and 48 common problems,",solver(),"active")
