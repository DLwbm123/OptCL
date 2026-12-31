"""Dense algebra and effective parameter differences are tested separately."""
import copy
import json
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_probe_v364.optimizer import WindowStep,gram_error
from matrix_level_v371.optimizer import LevelStep,dot,norm,rotate,apply

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18059)


@torch.no_grad()
def test():
    args=dict(device="cuda",dtype=torch.double)
    w,p,g=torch.randn(3,64,9,13,**args)
    z=torch.randn(64,13,1,**args)
    z=z/norm(z)
    eye=torch.eye(13,**args)
    q=(eye-2*z@z.mT)[:,:,:6]
    rho=torch.rand(64,1,6,**args)
    h=rho/(1+rho)
    t=torch.randn(64,9,6,**args)
    errors=[]
    for anchor in (False,True):
        v=w@q-t if anchor else torch.zeros_like(t)
        y=p-((p@q+v)*h)@q.mT
        prec=eye+(q*rho)@q.mT
        dense=torch.linalg.solve(prec,(p-(v*rho)@q.mT).mT).mT
        errors.append((y-dense).abs().max().item())
        x,deg=rotate(p,y,g)
        assert not deg.any()
        u=apply(w,p,g,q,t,h.squeeze(1),anchor,True,None)-w
        errors.extend([(x-u).abs().max().item(),(norm(p)-norm(x)).abs().max().item(),
                       dot(x-p,g).abs().max().item()])
        change=.5*((((x@q+v)**2-(p@q+v)**2)*h).sum((1,2)))
        assert (change+.25*dot(x-p,x-p).flatten()<=1e-10).all()
    assert max(errors)<1e-10
    for a,b in ((p,torch.zeros_like(p)), (g,y)):
        delta,deg=rotate(a,b,g)
        assert deg.all() and torch.equal(delta,a)

    def params(src):
        return [torch.nn.Parameter(v.detach().clone())for v in src]
    initial=[.1*torch.randn(*s,device="cuda") for s in [(12,64),(12,64),(35,12),(7,64),(1,128),(12,)]]
    groups=[params(initial)for _ in range(6)]
    opts=[WindowStep(groups[0],strength=0.),LevelStep(groups[1],strength=0.)]
    opts.extend(LevelStep(ps,anchor=a,match=b,diagnostics=True)
               for ps,(a,b) in zip(groups[2:],[(False,True),(True,True),(False,False),(True,False)],strict=True))
    def diff(i,j):
        return torch.stack([(x-y).abs().max()for x,y in zip(groups[i],groups[j],strict=True)]).max().item()
    for tick in range(1,91):
        gs=[torch.randn_like(v)for v in initial]
        if tick==53:
            gs[0].zero_()
        for ps,opt in zip(groups,opts,strict=True):
            for param,grad in zip(ps,gs,strict=True):
                param.grad=grad
            opt.step()
        if tick==40:
            assert all(diff(0,j)==0 for j in range(1,6))
        if tick==41:
            assert all(diff(0,j)>0 for j in range(2,6))
        if tick==57:
            for j in (2,3):
                ps=params(groups[j])
                opt=LevelStep(ps)
                opt.load_state_dict(copy.deepcopy(opts[j].state_dict()))
                groups.append(ps)
                opts.append(opt)
    assert diff(0,1)==diff(2,6)==diff(3,7)==0
    audit=[opt.report()for opt in opts[2:6]]
    assert all(s["changed"]>0 for s in audit)
    assert max(gram_error(opt)for opt in opts)<1.e-3
    return dict(problems=128,dense=max(errors),steps=90,resume=0.,zero=0.,signals=audit)


out=test()
print(out["dense"],out["resume"],out["zero"],flush=True)
(here/"results/math.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
