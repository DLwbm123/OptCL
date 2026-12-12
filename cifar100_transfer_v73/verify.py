"""Compare the compensator with a direct augmented least-squares solve."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.prior import reconcile
from response_optimizer.step import contrast, transfer, factor


def check():
    torch.manual_seed(818)
    torch.set_num_threads(1)
    worst = 0.
    for n,d in [(64,32),(20,48),(70,14)]:
        for i in range(10):
            x = torch.randn(n,d,dtype=torch.double)
            if i%2:
                x[:,0] = x[:,1]
            w0 = torch.randn(10,d,dtype=torch.double)
            y = contrast(torch.randn(n,10,dtype=torch.double))
            if i==0:
                y = contrast(x@w0.T)
            ref,_ = transfer(x,y)
            w,b,stats = reconcile(x,y,w0,ref,"prior")
            rho = factor(x)[2]
            X = torch.cat((x,torch.ones(n,1)),1)
            M = torch.cat((X,rho.sqrt()*torch.eye(d,d+1,dtype=x.dtype)),0)
            target = torch.cat((y,rho.sqrt()*(w0-w0.mean(0)).T),0)
            sol = torch.linalg.lstsq(M,target).solution
            error = float((torch.cat((w.T,b[None]),0).double()-sol).abs().max())
            worst = max(worst,error)
            if i==0:
                torch.testing.assert_close(w,(w0-w0.mean(0)).float(),atol=1.e-6,rtol=1.e-6)
            w1,b1,_ = reconcile(x,y,w0+torch.randn(1,d),ref,"prior")
            torch.testing.assert_close(w,w1,atol=1.e-6,rtol=1.e-6)
            torch.testing.assert_close(b,b1,atol=1.e-6,rtol=1.e-6)
            w2,_,_ = reconcile(x,y,w0,ref,"matchednorm")
            torch.testing.assert_close(w2.norm(),ref.norm())
    assert worst<1.e-6
    print("30 augmented ridge and invariance cases. Worst absolute error",worst)


if __name__=="__main__":
    check()
