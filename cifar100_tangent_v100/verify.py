"""Test the class factorization, a directional derivative and the two matched updates."""
import torch
from risk import overlap,slope
from steer import remember,steer,summary

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(51303)
peak=0.
for i in range(21):
    d=[12,20,29][i%3]
    old=None
    if i%4:
        n=30 if i%2 else 90
        a=torch.randn(4*d,d)
        old=(torch.randn(n,d),a.T@a,n*10)
    y=torch.arange(10).repeat(7)
    raw=torch.randn(len(y),d)
    if i%5==0:
        raw[:,-2:]=raw[:,:2]
    z=raw.clone().requires_grad_(True)
    value=overlap(z,y,old)
    grad,=torch.autograd.grad(value,z)
    ambient,_,stats=slope(raw,y,old,True)
    assert (grad-ambient).abs().max()<1.e-9
    desired=grad-torch.cat((raw,torch.ones(len(raw),1)),dim=1)@(
        torch.linalg.pinv(torch.cat((raw,torch.ones(len(raw),1)),dim=1))@grad)
    part,q,_=slope(raw,y,old)
    peak=max(peak,float((part-desired).abs().max()))
    h=torch.randn_like(z)
    eps=1.e-5
    check=lambda delta:overlap(raw+delta*(h-q@(q.T@h)),y,old)
    expected=(check(eps)-check(-eps))/(2*eps)
    assert abs(expected-(part*h).sum())<1.e-7
assert peak<1.e-8
print("projected analytic derivative vs dense pseudoinverse",peak)
maxerr=0.
for k in range(10):
    n=22+k
    previous=None
    for _ in range(k):
        previous=remember(torch.randn(n),previous)
    for a in (0.,1.e-7,.1,.34,.7,1.):
        d,g=torch.randn(2,n)
        if not a:
            assert steer(d,a,g,previous) is None
            continue
        x,log=steer(d,a,g,previous)
        y,report=steer(d,a,g,previous,True)
        stats=summary([log])
        assert stats["slack"]>=-1.e-8 and stats["identity"]<=1.e-8
        maxerr=max(maxerr,stats["identity"])
        if previous is not None:
            assert torch.allclose(previous@x,a*(previous@d),atol=1.e-9)
            # Null-space basis from an independent full decomposition.
            basis=torch.linalg.svd(previous,full_matrices=True)[2][k:]
        else:
            basis=torch.eye(n)
        r=(basis@d).norm()*a
        v=basis@g
        target=d+basis.T@v*r/v.norm()
        result=a*(d-basis.T@(basis@d))+basis.T@(basis@target)*r/(basis@target).norm()
        assert (result-x).abs().max()<1.e-8
        assert torch.allclose(x.norm(),y.norm(),atol=1.e-9)
        assert abs((x-y)@d)<1.e-9 and (x-y)@g>=-1.e-9
        assert abs((x-a*d).norm()-(y-a*d).norm())<1.e-9
print("first order identity, null space solution and mirror controls",maxerr)
