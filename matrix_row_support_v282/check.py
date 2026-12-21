"""Independent primal projections, scaled reference and optimizer resumption."""
from copy import deepcopy
import math
import torch
from optimizer import MatchedRow,matched,RowDual


def primal(v):
    # Dykstra in the original variables.
    x = v*2.
    a,b = torch.zeros_like(x),torch.zeros_like(x)
    for _ in range(2000):
        z = x+a
        y = z-z.mean(0,keepdim=True)
        a = z-y
        z = y+b
        w = z/z.norm(dim=1,keepdim=True).clamp_min(1.)
        b = z-w
        if (w-x).norm()<1.e-13 and w.mean(0).norm()<1.e-12:
            return w
        x = w
    raise ArithmeticError("reference did not converge")


torch.manual_seed(30468)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
counts=[0,0]
worst=[]
fail=0
for m,n in ((4,6),(10,6),(10,128),(24,17)):
    for i in range(30):
        v = torch.randn(m,n)
        if i%4==0:
            v[0]*=4.
        v -= v.mean(0,keepdim=True)
        v *= math.sqrt(m)/v.norm()
        cap = math.sqrt(m)*.8
        z = v*(.8 if i%3==0 else .4)
        ref = primal(v)
        scale = min(.8,(z*v).sum()/(ref*v).sum())
        y,c = matched(z,.5,26,.005,cap,.01)
        if c[1]:
            diff = (y-scale*ref).norm()/z.norm()
            assert diff<=c[7]+1.e-10
            assert c[8:].max()<1.e-10
            assert y.norm(dim=1).max()<=.8+1.e-10
            assert y.mean(0).norm()<1.e-11
            counts[int(c[2])]+=1
            worst.append(float(diff))
        else:
            assert torch.equal(z,y)
            fail+=1
        b,d = matched(z.float(),.5,1,.000001,cap,.000001)
        assert not d[1] and torch.equal(z.float(),b)
assert min(counts)>20
assert matched(z*0,.5,26,.005,cap,.01)[0].count_nonzero()==0
print("120 examples, free and limited",counts,"rejected",fail,"max observed",max(worst))
for cond in (True,False):
    net=torch.nn.Linear(13,7)
    again=deepcopy(net)
    other=deepcopy(net)
    opt=MatchedRow(net.parameters(),condition=cond,iterations_row=26)
    alt=MatchedRow(again.parameters(),condition=cond,iterations_row=26)
    base=RowDual(other.parameters(),condition=cond,iterations_row=26)
    for phase in (0,1):
        for i in range(24):
            x,y=torch.randn(10,13),torch.randint(7,(10,))
            for model,op in ((net,opt),(again,alt),(other,base)):
                op.zero_grad()
                torch.nn.functional.cross_entropy(model(x),y).backward()
                op.step()
            if i==11:
                alt=MatchedRow(again.parameters())
                alt.load_state_dict(deepcopy(opt.state_dict()))
            assert all(torch.equal(a,b) for a,b in zip(net.parameters(),again.parameters()))
            if cond:
                assert all(torch.equal(a,b) for a,b in zip(net.parameters(),other.parameters()))
        stat=opt.finish_task()
        alt.finish_task()
        base.finish_task()
        if not phase and not cond:
            assert stat["row_stats"][0][0]==24.
        assert all("row" not in x for x in opt.state.values())
print("96 steps, 4 reloads, bypass and phase change pass")
