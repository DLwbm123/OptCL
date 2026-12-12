"""No task data. Compare the blocked and whole-vector encoders and both inverses."""
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from response_optimizer.undo import encode,restore,same
from response_optimizer.tiled import selected_into,restore_into,verify


def matches(old,want,tile):
    full,code,diag = encode(old,want)
    a = list(old.split(32743))
    b = list(want.clone().split(43387))
    out = list(torch.empty_like(old).split(51713))
    brief,small = selected_into(out,a,b,tile)
    x = torch.cat(out)
    assert same(full,x).all()
    for u,v in zip(code,brief):
        assert u.dtype==v.dtype and u.shape==v.shape
        assert same(u,v).all() if u.is_floating_point() else torch.equal(u,v)
    for k in ("n","bytes","energy","one","best_gain","distortion"):
        assert math.isclose(diag[k],small[k],rel_tol=1.e-12,abs_tol=1.e-30)
    assert verify(out,brief,a,tile=tile)
    assert same(restore(x,brief),old).all()
    restore_into(out,code,tile=tile+1)
    assert same(torch.cat(out),old).all()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(359001)
    torch.use_deterministic_algorithms(True)
    count=0
    for n in (1,13,255,256,257,768,1023,1024,1025,1537,32745,65537,262144,262171,11176512):
        old=torch.randn(n)*.01
        old[::197]=-0.
        want=old+torch.randn_like(old)*.0001
        for tile in ((1024,1537) if n>262144 else (1,7,1024)):
            matches(old,want,tile)
            count+=1
    for n in (1024,1026,75678):
        # Equal gains across the boundaries of the first and last tiles.
        base=torch.zeros(n)
        base[::3]=-0.
        for desired in (base,torch.arange(n).remainder(16).float()*.02):
            matches(base,desired,2)
            count+=1
    try:
        selected_into([base],[base],[base.clone()])
    except ValueError:
        pass
    else:
        raise AssertionError("alias accepted")
    print("equal endpoints, five payload tensors and inverse for",count,"cases")


if __name__=="__main__":
    main()
