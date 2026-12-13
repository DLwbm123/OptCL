import torch
from plan import solve, margin
from torch.nn.functional import cross_entropy

torch.manual_seed(137)
for i in range(24):
    z=torch.randn(8,32,dtype=torch.float64,device="cuda",requires_grad=True)
    y=torch.arange(8,device="cuda")
    loss=margin(z,y)
    ce=cross_entropy(z,y,reduction="none")
    assert torch.allclose(loss,ce.expm1().log().mean())
    b=torch.autograd.grad(loss,z)[0].flatten()
    a=torch.randn_like(b) if i else -b
    rows=solve(a,b,b,torch.randn_like(a).sign())
    for k,row in rows.items():
        assert row["new"]<=-row["required"]
        assert (row["required"]==0)==(k=="plain")
print("24 checks passed")
