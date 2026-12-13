"""Test complete pairwise erosion and the spectrum of the scrambled control."""
import torch
from direction import flat,Planes,scramble,signed,erosion


def sv(z,shape):
    return torch.linalg.svdvals(z.reshape(shape).cpu())


torch.manual_seed(128)
dev="cuda" if torch.cuda.is_available() else "cpu"
ps=[torch.randn(*d,dtype=torch.float64,device=dev) for d in [(5,7),(5,7),(3,2,3,3),(8,1),(1,8)]]
geo=Planes(ps,10)
u=flat(ps)
v=scramble(ps,u,232)
assert torch.equal(v.abs(),u.abs()) and not torch.equal(u,v)
for form,a,b in zip(geo.shapes,u.split(geo.sizes),v.split(geo.sizes)):
    assert torch.allclose(sv(a,form),sv(b,form),rtol=0.,atol=1.e-12)
assert erosion(geo,u,u)==0 and erosion(geo,u,-u)>0
for axis in [False,True]:
    count=0
    for _ in range(40):
        j=torch.randn_like(u)
        x=torch.randn_like(u)
        g=torch.randn_like(u)
        h=signed(geo,u,x,axis)
        d,active,_=geo.change(j,g,h,axis)
        count+=int(active)
        old=signed(geo,u,x,axis,True)
        new=signed(geo,u,x+d,axis,True)
        assert new<=old+1.e-12 and g@d<=1.e-12 and h@d<=1.e-12
        for form,a,b in zip(geo.shapes,j.split(geo.sizes),(j+d).split(geo.sizes)):
            assert torch.allclose(sv(a,form),sv(b,form),rtol=0.,atol=1.e-12)
    assert count>0
print("plane loss nonincrease, current guard, spectra and signed control verified on",dev)
