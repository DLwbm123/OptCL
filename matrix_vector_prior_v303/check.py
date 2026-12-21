"""Verify the two vector movements against unmodified updates."""
import torch
from copy import deepcopy
from optimizer import Separate,SeparateRows,AdaptiveMetric,RowDual

torch.manual_seed(1062)
torch.set_num_threads(1)
for new,base in ((Separate,AdaptiveMetric),(SeparateRows,RowDual)):
    for structured in (True,False):
        x=torch.randn(48,64)
        if structured:
            x=x[:,:1]@x[:1]
        p=[torch.nn.Parameter(x),torch.nn.Parameter(torch.zeros(48)),torch.nn.Parameter(torch.randn(()))]
        q=deepcopy(p)
        op=new(p)
        ref=base(q)
        for stage in range(3):
            for t in range(15):
                for a,b in zip(p,q,strict=True):
                    a.grad=b.grad=torch.randn_like(a)
                op.step()
                ref.step()
                assert torch.equal(p[0],q[0])
                assert all(torch.equal(a,b)!=structured for a,b in zip(p[1:],q[1:],strict=True))
            a,b=op.finish_task(),ref.finish_task()
            assert a["history_bytes"]==b["history_bytes"]
            for _,old,k,ss,w,sso,wo in a["vectors"]:
                assert k==15 and ss>0 and w>0
                assert (old<1. and ss>sso and w>wo) if structured else (old==1. and ss==sso and w==wo)
print("Two matrix rules, three boundaries, structured and unstructured vector paths passed.")
