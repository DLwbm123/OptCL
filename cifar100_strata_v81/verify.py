"""Independent two-risk check, scale invariance, and hard null cases."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from strata import allocate,canonical
from pacs_relative_v79.budget import select
from pacs_shadow_v77.allocation import solve


def test():
    rng=np.random.default_rng(8177)
    gaps=[]
    for i in range(100):
        d=rng.normal(size=(3,21))
        z=rng.uniform(.02,.99,size=21)
        if i%4==0:
            d[0]=d[1]
        k=(d*z)@d.T
        g=d@d.T
        histories=rng.normal(size=(i%9+1,3,17))
        h=histories@histories.transpose(0,2,1)
        a,logs=allocate(k,g,h,"strata")
        b,scaled=allocate(k,g,h*rng.lognormal(size=(len(h),1,1),sigma=3.),"strata")
        assert abs(logs["worst"]-scaled["worst"])<1.e-6
        assert logs["worst"]<.381968
        _,pooled=allocate(k,g,h,"pooled")
        assert logs["worst"]<=pooled["worst"]+1.e-6
        q=k.sum(1)
        mat=np.block([[np.array([[k.sum()]]),q[None]],[q[:,None],g]])
        _,ref=select(mat,h.sum(0),"relative")
        ideal=np.array(pooled["ideal"])
        other=canonical(g,np.array(ref["ideal"]))
        assert np.linalg.norm(ideal-other)<1.e-8
        if i%4==0:
            assert abs(ideal[0]-ideal[1])<1.e-8
        else:
            assert abs(pooled["value"]-ref["optimum"])<1.e-6
        # In singular cases both formulations must price the very same
        # coefficient vector, since equal new responses may move old heads differently.
        normalized=mat/(ideal@(2*q-g@ideal))
        normalized[0,0]=1.
        o=h.sum(0)
        _,direct=solve(normalized,o/(ideal@o@ideal))
        assert abs(pooled["value"]-direct["loss"])<1.e-6
        if len(h)==1:
            assert abs(pooled["value"]-logs["worst"])<1.e-6
        gaps.append(logs["gap"])
    assert allocate(0*k,g,h,"strata")[1]["weak"]
    assert allocate(k,g,0*h,"strata")[1]["weak"]
    print("100 history collections, largest certified gap",max(gaps))


if __name__=="__main__":
    test()
