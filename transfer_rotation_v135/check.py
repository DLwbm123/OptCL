"""Small rectangular and rank-deficient controls, including an unpaired axis."""
import torch
from rotate import directions, transform, apply

gen=torch.Generator().manual_seed(135)
torch.set_num_threads(1)
tested=0
for m,n in [(8,13),(25,8),(6,6),(32,49)]:
    for rank in (2,min(m,n)):
        d=(torch.randn(m,rank,generator=gen)@torch.randn(rank,n,generator=gen)).double()
        g=torch.randn(m,n,generator=gen,dtype=torch.double)
        basis=directions(d,{"test":g},gen)
        for side in ("left","right","both"):
            v=transform(d,basis,"test",side,10)
            assert torch.allclose(torch.linalg.svdvals(v),torch.linalg.svdvals(d),atol=1e-11)
            if side=="left":
                assert torch.allclose(v.T@v,d.T@d,atol=1e-11)
            if side=="right":
                assert torch.allclose(v@v.T,d@d.T,atol=1e-11)
            minus=transform(d,basis,"test",side,-10)
            assert ((v-minus)*g).sum() <= 1e-10
            start=torch.randn(m,n,generator=gen,dtype=torch.double)
            leaf=torch.zeros(m,n)
            cert=apply([(leaf,start,d)],[basis],"test",side,10,1e-5)
            err=(torch.linalg.svdvals(leaf.double()-start)-torch.linalg.svdvals(d)).norm()/d.norm()
            assert float(err)<=cert["spectrum"]+1e-12
            tested+=1
print("Verified",tested,"controls")
