"""Check finite, layerwise matched motion and equal costs at the reference action."""
import torch
import numpy as np
from matching import match,controls
from calibrate import total
from planes import Axes


def check():
    torch.manual_seed(912)
    rng=np.random.default_rng(715)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    rand=lambda *shape:torch.randn(*shape,device=dev,dtype=torch.float64)
    params=[rand(7,4),rand(6,3,2,2),rand(4,6)]
    d=rand(sum(x.numel() for x in params))
    tests=0
    for right in (False,True):
        ax=Axes(params,d,right)
        sizes=ax.lengths
        for j in range(10):
            n=len(ax.scale)
            x,y=[.17*ax.scale*torch.randint(-1,2,(n,),device=dev) for _ in range(2)]
            if j==0:
                x[:sizes[0]]=0.
            a,b=match(x,y,sizes)
            assert (a.abs()<=x.abs()+1.e-10).all() and (b.abs()<=y.abs()+1.e-10).all()
            for factor in (1.,.5):
                left,right_step=ax.change(factor*a),ax.change(factor*b)
                for idx,(m,u,v,z) in enumerate(zip(params,left.split(ax.sizes),right_step.split(ax.sizes),d.split(ax.sizes))):
                    torch.testing.assert_close(u.norm(),v.norm(),atol=1.e-10,rtol=1.e-9)
                    before=torch.linalg.svdvals(z.view(len(m),-1))
                    for step in (u,v):
                        after=torch.linalg.svdvals((z+step).view(len(m),-1))
                        torch.testing.assert_close(after,before,atol=1.e-10,rtol=1.e-9)
                    tests+=1
            ix=rng.integers(0,3,size=n)
            g=rng.uniform(size=(n,3))
            g[:,0]=0.
            deb,meta=controls(g,ax.scale.cpu().numpy(),sizes,ix,111)
            for v in deb.values():
                assert abs(total(v,ix)-total(g,ix))<1.e-10
    print("passed",dev,tests,"matched matrix pairs",flush=True)


if __name__=="__main__":
    check()
