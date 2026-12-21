"""Confirm equal norm, original ray, fallback and zero behavior."""
import torch
from optimizer import constrained,matched
torch.manual_seed(24407)
torch.set_num_threads(1)
total=0
rejected=0
for dtype in (torch.float64,torch.float32):
    for rows,cols in ((3,9),(10,14),(7,192)):
        for k in range(18):
            x=torch.randn(rows,cols,dtype=dtype)
            if k==0:
                x.zero_()
            x[0]*=1+k%4
            x=x-x.mean(0)
            it=26 if k%4 else 0
            result,info=matched(x,.5,it,.005)
            value,d=constrained(x,.5,it,.005)
            assert abs(result.norm()-value.norm())<=1.e-6*x.norm()
            assert max(info[7:9])<=1.e-6
            assert torch.allclose(result*x.norm(),x*result.norm(),rtol=1.e-5,atol=1.e-6)
            if not d[1]:
                rejected+=1
                assert torch.equal(x,result)
            total+=1
print("norm and ray checks",total,"fallback or zero",rejected)
