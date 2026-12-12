import sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.readout import JointReadout
from press import deleted


def check():
    torch.manual_seed(539)
    torch.set_num_threads(1)
    x = torch.randn(130,17)
    labels = torch.arange(130)//65*10 + torch.arange(130)%10
    head = JointReadout(17,20,"cpu")
    head.observe(x[:65],labels[:65],10)
    loo,_,rho = deleted(x[65:],labels[65:],head)
    u = F.normalize(x.double(),dim=1)
    h = torch.cat((u,u.new_ones((len(u),1))),1)
    z = F.one_hot(labels,20).double()
    reg = torch.eye(18,dtype=torch.double)[:-1]*rho.sqrt()
    residuals = []
    for i in range(65,130):
        ids = torch.arange(130)!=i
        w = torch.linalg.lstsq(torch.cat((h[ids],reg)),torch.cat((z[ids],torch.zeros(17,20)))).solution
        residuals.append(float((h[i]@w-loo[i-65]).abs().max()))
    assert max(residuals)<1.e-10
    print("All 65 explicit deletions, max logit error",max(residuals))


if __name__=="__main__":
    check()
