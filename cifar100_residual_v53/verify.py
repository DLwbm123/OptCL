from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

import torch
from torch.nn import functional as F
from witness import Directions, JointReadout


def test():
    torch.manual_seed(719)
    old, new = torch.randn(100,64),torch.randn(70,64)
    y = torch.arange(70)%10+10
    past = JointReadout(64,100,"cpu")
    past.observe(old,torch.arange(100)%10,10)
    ctl = Directions(past,new,y,1,"centered")
    h = new.clone().requires_grad_()
    loss = .5*(F.normalize(h)@ctl.w+ctl.b-F.one_hot(y,20)).square().sum()
    true, = torch.autograd.grad(loss,h)
    torch.testing.assert_close(-true,ctl.raw(h,y),atol=2.e-7,rtol=1.e-5)
    head = torch.nn.Linear(64,20)
    z = head(h)
    orig, = torch.autograd.grad(F.cross_entropy(z[:,10:],y-10),h)
    out = ctl.backward(h.detach(),head.weight.detach(),y,orig)
    add = orig-out
    assert add.sum(0).norm()<1.e-6
    groups = (add@head.weight.T).view(len(h),2,10)
    assert (groups-groups.mean(2,keepdim=True)).abs().max()<1.e-8
    assert (add*true).sum()<0
    torch.testing.assert_close(orig.norm(),add.norm())
    print("Independent autograd, centered constraints, per-group contrasts and trust radius passed.")


if __name__=="__main__":
    test()
