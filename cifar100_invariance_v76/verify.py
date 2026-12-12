from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_optimizer.readout import JointReadout
from protect import constrained,append,diagnostic


def test():
    torch.manual_seed(76)
    torch.set_num_threads(1)
    worst = 0.
    delta = []
    for i in range(30):
        d = 40
        h = JointReadout(d,50,"cpu")
        x = torch.randn(240,d)
        y = torch.arange(20).repeat(12)
        h.observe(x,y,20)
        a = torch.randn(100,d)
        b = torch.randn(100,d)
        if i%3==0:
            b[10:] = b[:90].clone()
            b[-10:] = b[:10]
        if i%3==1:
            b = b[:10].repeat(10,1)
        labels = torch.arange(20,30).repeat(10)
        ref = append(h,b,labels,30)
        out,v = constrained(h,a,b,labels,30,"protect")
        rand,r = constrained(h,a,b,labels,30,"random")
        _,u = constrained(h,a,b,labels,30,"ordinary")
        _,w = constrained(h,a,b,labels,30,"columns")
        assert v["rank"]==r["rank"]
        assert u["ratio"]<=w["ratio"]+1.e-9 and w["ratio"]<=v["ratio"]+1.e-9
        assert u["ratio"]<=r["ratio"]+1.e-9
        worst=max(worst,v["new_rows"],v["centroid"])
        delta.append(w["centroid"])
        diagnostic(b,labels,ref,out)
    assert max(delta)>1.e-6
    print("30 full and rank-deficient designs checked. Maximum protected drift",worst)


if __name__=="__main__":
    test()
