"""GPU algebra, optimizer identity, randomized control and resumption tests."""
import copy,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_marginal_v372.optimizer import MarginalAdam,marginal,solve

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18060)


@torch.no_grad()
def check():
    args=dict(device="cuda",dtype=torch.double)
    w=torch.randn(128,7,19,**args)
    y=torch.randn(128,7,5,**args)
    x=torch.randn(128,19,1,**args)
    x=x/torch.linalg.vector_norm(x,dim=(1,2),keepdim=True)
    q=(torch.eye(19,**args)-2*x@x.mT)[:,:,:5]
    h=torch.linspace(0,.055*(31/32),5,**args).expand(128,5)
    d=marginal(torch.randn_like(w).exp(),1e-8)
    d[:64,:,:]=.5
    r=h[:,None]/(1.-h[:,None])
    out,trace=solve(w,q,y,h,d,True)
    a=torch.diag_embed(d.squeeze(1))+(q*r)@q.mT
    exact=torch.linalg.solve(a,(w*d+(y*r)@q.mT).mT).mT
    err=(out-exact).abs().max().item()
    assert err<3.e-8 and trace[1].item()<4.e-8
    isotropic,_=solve(w,q,y,h,torch.ones_like(d),False)
    assert (isotropic-w+((w@q-y)*h[:,None])@q.mT).abs().max()<1e-9
    pattern=(torch.randint(0,2,(128,19,1),device="cuda")*2.-1.).double()
    diff_metric=((q*pattern).mT@((q*pattern)/d.mT)-q.mT@(q/d.mT)).abs().max().item()
    assert diff_metric<1e-14

    def group(z):
        return [torch.nn.Parameter(t.detach().clone())for t in z]
    sample=[.1*torch.randn(*s,device="cuda")for s in [(7,64),(7,64),(35,13),(1,128),(7,)]]
    params=[group(sample)for _ in range(6)]
    opts=[torch.optim.Adam(params[0],lr=5.e-5),MarginalAdam(params[1],gain=0.)]
    opts.extend(MarginalAdam(ps,mode=mode,diagnostics=True)
                for ps,mode in zip(params[2:],("metric","identity","sign","reset"),strict=True))
    def diff(i,j):
        return torch.stack([(x-y).abs().max()for x,y in zip(params[i],params[j],strict=True)]).max().item()
    first={}
    for tick in range(1,111):
        g=[torch.randn_like(w)for w in sample]
        for ps,opt in zip(params,opts,strict=True):
            for p,v in zip(ps,g,strict=True):
                p.grad=v
            opt.step()
        for j in (0,3,4,5):
            if j not in first and diff(2,j)>0.:
                first[j]=tick
        if tick==57:
            for j in range(2,6):
                ps=group(params[j])
                opt=MarginalAdam(ps)
                opt.load_state_dict(copy.deepcopy(opts[j].state_dict()))
                params.append(ps)
                opts.append(opt)
    assert first=={0:45,3:45,4:45,5:65},first
    assert diff(0,1)==0 and max(diff(j,j+4)for j in range(2,6))==0
    tests=[opt.report()for opt in opts[2:6]]
    return dict(problems=128,error=err,inverse=trace[1].item(),sign=diff_metric,
                first=first,resume=0.,identity=0.,steps=110,audit=tests)


out=check()
print(out["error"],out["first"],flush=True)
(here/"results/math.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
