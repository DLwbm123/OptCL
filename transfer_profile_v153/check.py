"""Verify invariance, derivatives and the distinction between shared and individual offsets."""
import torch
from torch.nn import functional as F
from criterion import gap,intercept,terms

torch.manual_seed(162)
device = "cuda" if torch.cuda.is_available() else "cpu"
checks = 0
maximum = 0.
for m in (20,137):
    for rep in range(8):
        z = (torch.randn(60,m,dtype=torch.float64,device=device)*2).requires_grad_()
        old = torch.randperm(m,device=device)[:10].sort().values
        vocab = torch.arange(m,device=device)
        candidates = vocab[~torch.isin(vocab,old)]
        y = candidates[torch.randint(len(candidates),(len(z),),device=device)]
        q = torch.randn(len(z),10,dtype=z.dtype,device=device).softmax(1)
        def scores(w):
            b,err = intercept(gap(w.detach(),old).cpu().numpy())
            assert err<1.e-12
            return terms(w,y,q,old,b),b
        loss,b = scores(z)
        fixed = .5*(loss["teacher"]+loss["current"])
        truth = .5*(F.cross_entropy(z,y,reduction="none")-(z.log_softmax(1)[:,old]*q).sum(1))
        assert torch.allclose(fixed,truth,atol=1.e-11,rtol=1.e-11)
        assert loss["profile"].mean()<=fixed.mean()+1.e-11
        f = loss["profile"].mean()
        g = torch.autograd.grad(f,z)[0]
        assert abs(float(g[:,old].sum()))<1.e-12
        for shift in (-13., 1.25, 19.):
            w = z.detach().clone()
            w[:,old] += shift
            w.requires_grad_()
            new,b1 = scores(w)
            assert abs(b1-b+shift)<1.e-11
            assert torch.allclose(loss["profile"],new["profile"],atol=1.e-11,rtol=1.e-11)
            assert torch.allclose(g,torch.autograd.grad(new["profile"].mean(),w)[0],atol=1.e-11,rtol=1.e-11)
            checks += 1
        direction = torch.randn_like(z)
        derivative = (scores(z.detach()+1.e-5*direction)[0]["profile"].mean()-
                      scores(z.detach()-1.e-5*direction)[0]["profile"].mean())/2.e-5
        maximum = max(maximum,abs(float(derivative-(g*direction).sum())))
assert maximum<1.e-8
print("verified",checks,"shift/gradient identities and 16 directional tests, max error",maximum,device)
