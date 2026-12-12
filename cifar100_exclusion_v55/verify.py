import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from exclude import gram,protected,stored,aug
from response_optimizer.step import transfer,contrast


def check():
    torch.manual_seed(345)
    torch.set_num_threads(1)
    diffs = []
    for i in range(50):
        old = torch.randn(50,16)+1.
        x = torch.randn(80,16)+2.
        target = contrast(torch.randn(80,10))
        moment = gram(old)
        w,b = protected(x,target,moment)
        u,c = transfer(x,target)
        rho = (x.double()-x.double().mean(0)).square().sum()/16
        reg = torch.eye(17,dtype=torch.double)[:16]*rho.sqrt()
        design = torch.cat((aug(x),aug(old)*(80/50)**.5,reg))
        y = torch.cat((target.double(),torch.zeros(66,10)))
        fit = torch.linalg.lstsq(design,y).solution
        diffs.append(float((fit.float()-torch.cat((w.T,b[None]))).abs().max()))
        assert stored(x,w,b,moment)[0]<=stored(x,u,c,moment)[0]+1.e-6
    assert max(diffs)<1.e-5
    print("Largest augmented-design discrepancy",max(diffs))


if __name__=="__main__":
    check()
