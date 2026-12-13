"""Check stored-coordinate translation and the exact two-factor identity."""
import torch
from torch.nn import functional as F
from effects import inspect,score


def main():
    torch.set_num_threads(1)
    torch.manual_seed(378202)
    worst=0.
    for i in range(54):
        p=5+i%12
        k=10*(1+i%9)
        y=torch.arange(k).repeat(3)
        data=torch.randn(len(y),p,dtype=torch.double)
        v=F.pad(data,(0,1),value=1.)
        labels=F.one_hot(y,k+10).double()
        ends=[]
        for j in range(2):
            parts=dict(w=torch.randn(p+1,k+10,dtype=torch.double),x=torch.randn_like(data),
                       shift=torch.randn(p,dtype=torch.double))
            if i==0:
                parts["w"].zero_()
            ends.append(parts)
        record=inspect(v.T@v,v.T@labels,data,y,*ends)
        for a,side in zip("ab",ends):
            explicit=score(data+side["shift"],side["w"])
            expected=float((explicit-labels).square().sum()/len(y))
            worst=max(worst,abs(expected-record["cells"]["shift_"+a]["loss"])/max(expected,1.))
            for b,other in zip("ab",ends):
                z=score(side["x"],other["w"])
                outputs=record["cells"][a+b]
                assert abs(outputs["accuracy"]-100.*float((z.argmax(1)==y).double().mean()))<1.e-10
                assert abs(outputs["to_current"]-100.*float((z.argmax(1)>=k).double().mean()))<1.e-10
        for field,w in record["difference"].items():
            assert abs(w["total"]-w["head"]-w["feature"])<1.e-9
    assert worst<1.e-12
    print("108 checked affine offsets with 216 classification tables. Max relative loss error",worst)
    import run
    print("controller and upstream import OK")


if __name__=="__main__":
    main()
