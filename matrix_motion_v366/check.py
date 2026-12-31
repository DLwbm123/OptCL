"""GPU tests of the constrained solve, bitwise b=0 and restart at a mid-window tick."""
from pathlib import Path
import sys
import json
import copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_probe_v364.optimizer import WindowStep
from matrix_motion_v366.optimizer import SegmentStep, solve, dot

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18046)


def test_solve():
    # Include active lower and upper bounds, interior optima and inactive columns.
    n=192
    def random():
        return torch.randn(n,12,32,dtype=torch.float64,device="cuda")
    v,t=random(),random()
    v[0]=0.
    rho=torch.rand(n,1,32,dtype=torch.float64,device="cuda")
    rho[:,:,:2]=0.
    rho[1]=0.
    r=1.-(1.+rho).pow(-5)
    lam=r/(1.-r)
    u=t+random()+torch.linspace(-3.,8.,n,device="cuda",dtype=v.dtype)[:,None,None]*v
    c,c0,_,a=solve(u,t,v,r)
    z=u-c
    derivative=z-u+lam*(z-t-a*v)
    stationarity=-dot(lam*(z-t-a*v),v)
    error=torch.where(a==0,(-stationarity).clamp_min(0),
                      torch.where(a==4,stationarity.clamp_min(0),stationarity.abs()))
    assert ((a==0).any() and (a==4).any() and ((a>0)&(a<4)).any())
    assert a.min()>=0 and a.max()<=4 and a[0]==a[1]==0
    matched=solve(u,t,v,r,mode="length")[0]
    normerr=(dot(matched,matched)-dot(c,c)).abs().max()
    cost=lambda y,b:dot(y-u,y-u)+dot(lam*(y-t-b*v),y-t-b*v)
    excess=(cost(z,a)-cost(u-c0,0.)).clamp_min(0)
    assert excess.max()<1e-9
    flow=solve(u,t,v,r,mode="quadrature")[0]
    h=1./(1.+rho)
    expected=u-v
    for j in range(5):
        expected=t+h*(expected+v/5.-t)
    kkt=max(derivative.abs().max().item(),error.abs().max().item())
    assert kkt<1e-9 and normerr.item()<1e-9 and (expected-u+flow).abs().max()<1e-10
    return dict(kkt=kkt,length_error=normerr.item(),flow_error=(expected-u+flow).abs().max().item(),
                test_cases=n)


def params(initial):
    return [torch.nn.Parameter(p.detach().clone()) for p in initial]


def distance(a,b):
    return torch.stack([(x-y).abs().max() for x,y in zip(a,b,strict=True)]).max().item()


@torch.no_grad()
def test_steps():
    initial=[torch.randn(*shape,device="cuda") for shape in [(12,64),(12,64),(35,12),(7,64),(1,128),(12,)]]
    p=[params(initial) for _ in range(3)]
    opts=[WindowStep(p[0]),SegmentStep(p[1],cap=0.),SegmentStep(p[2],diagnostics=True)]
    largest=0.
    for step in range(1,86):
        g=[torch.randn_like(v) for v in initial]
        for a,opt in zip(p,opts,strict=True):
            for w,d in zip(a,g,strict=True):
                w.grad=d
            opt.step()
        if step==44:
            assert distance(p[0],p[2])==0
        if step==53:
            p.append(params(p[2]))
            new=SegmentStep(p[-1],diagnostics=True)
            new.load_state_dict(copy.deepcopy(opts[2].state_dict()))
            opts.append(new)
        largest=max(largest,distance(p[0],p[1]))
    assert largest==0 and distance(p[2],p[3])==0 and distance(p[0],p[2])>0
    assert opts[2].report()["events"]==5*9
    return dict(zero_cap=largest,resume=distance(p[2],p[3]),active_change=distance(p[0],p[2]))


out=dict(**test_solve(),**test_steps())
print(out,flush=True)
(here/"results/math.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
