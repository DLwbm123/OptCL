from types import SimpleNamespace
import torch
from contrast import Separator


def verify():
    torch.manual_seed(903)
    d = 64
    x = torch.randn(150,d)
    y = torch.randn(160,d)+.1
    x = torch.nn.functional.normalize(x.double())
    sk = SimpleNamespace(gram=x.T@x,rhs=x.T@torch.ones(len(x),1,dtype=torch.double),
                         counts=torch.tensor([len(x)],dtype=torch.double))
    head = torch.nn.Linear(d,30)
    hook = Separator(sk,y,2,"null")
    X = torch.randn(16,d,requires_grad=True)
    lbl = torch.arange(16)%10
    torch.nn.functional.cross_entropy(head(X)[:,-10:],lbl).backward()
    grad, weights = X.grad.clone(),head.weight.grad.clone()
    head.zero_grad(set_to_none=True)
    X.grad = None
    hook.check = report = []
    handle = head.register_forward_pre_hook(hook.attach)
    torch.nn.functional.cross_entropy(head(X)[:,-10:],lbl).backward()
    handle.remove()
    torch.testing.assert_close(weights,head.weight.grad,rtol=0,atol=0)
    correction = grad-X.grad
    groups = (correction@head.weight.detach().T).reshape(len(X),3,10)
    assert (groups-groups.mean(2,keepdim=True)).abs().max()<1.e-7
    assert (correction*X).sum(1).norm()<1.e-6
    assert abs(float((correction*grad).sum()))<1.e-6
    assert report[0]["ideal_descent"]>0 and abs(report[0]["ideal_norm"]-1)<1.e-5
    print("Equal head updates, equal norm, positive task descent, tangency and old contrast checks passed.")


if __name__=="__main__":
    verify()
