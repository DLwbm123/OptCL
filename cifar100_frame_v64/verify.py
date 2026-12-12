"""Check differential rotations against finite differences and explicit transport."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.frame import Rotation,remove_means,carry
from response_optimizer.readout import JointReadout


def check():
    torch.manual_seed(16)
    torch.set_num_threads(1)
    x = torch.randn(160,19,dtype=torch.double)
    labels = torch.arange(160)%10
    d = torch.randn_like(x)*.4
    for y in (None,labels):
        p = Rotation(x,y)
        h = 1.e-5
        def orth(x0):
            target = remove_means(F.normalize(x0,dim=1),y)
            c = p.u.T@target
            c.diagonal().add_(p.reg)
            u,_,vt = torch.linalg.svd(c)
            return u@vt
        delta = (F.normalize(x+h*d,dim=1)-F.normalize(x-h*d,dim=1))/(2*h)
        omega,_ = p.solve(delta)
        diff = (orth(x+h*d)-orth(x-h*d))/(2*h)
        e = float((omega-diff).abs().max())
        print("symmetric difference max error",e)
        assert e<1.e-8
        head = JointReadout(19,20,"cpu")
        prior = torch.randn_like(x)
        head.observe(prior,labels,10)
        out,_ = carry(head,x,x+d,labels,y is not None)
        out.observe(x+d,10+labels,20)
        ref = JointReadout(19,20,"cpu")
        ref.observe(torch.cat([prior@orth(x+d),x+d]),torch.cat([labels,labels+10]),20)
        assert torch.allclose(out(x),ref(x),rtol=0,atol=1.e-10)
        print("explicit sample refit error",float((out(x)-ref(x)).abs().max()))


if __name__=="__main__":
    check()
