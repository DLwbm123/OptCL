"""Algebra, coordinate symmetry, and optimizer lifecycle checks. CPU only."""
import copy
import json
from pathlib import Path
import sys
import torch
from torch import nn
from optimizer import Rule,MatrixOptimizer,unpack,merge,outer,inner,tr

here=Path(__file__).resolve().parent
cfg=json.loads((here/"plan.json").read_text())
sys.path.insert(0,str(here.parent/"matrix_gradient_profile_v203"))
from native import Rule as Earlier

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def mx(x):
    return float(x.abs().max())


def matrix(m,n):
    b=3
    z=torch.randn(b,m,n)
    exact=[torch.zeros(b,k,k) for k in (m,n)]
    prior=None
    errors={key:0. for key in ("diagonal","psd","rank_one","metric","first","work","finite","unit","identity")}
    for task in range(4):
        rule=Rule(z,"full",10,prior)
        if prior is None:
            ref=Earlier(z,"drift",10)
        else:
            a,d,x,y=unpack(prior,m,n)
            ident=torch.eye(m).expand(b,-1,-1)
            fm=rule.left.outward(ident)
            fn=rule.right.outward(torch.eye(n).expand(b,-1,-1))
            for sz,diag,line,f in ((m,a,x,fm),(n,d,y,fn)):
                M=torch.eye(sz)+sz*(torch.diag_embed(diag-line.square())+outer(line,line))
                errors["metric"]=max(errors["metric"],mx(tr(f)@M@f-torch.eye(sz)))
            errors["metric"]=max(errors["metric"],mx(rule.inward(z)-tr(fm)@z@fn),
                                 mx(rule.outward(z)-fm@z@tr(fn)))
        for j in range(10):
            g=torch.randn_like(z)
            if task==0:
                g[1]=0.
                g[2]=torch.arange(1,m+1)[:,None]*torch.arange(1,n+1)[None,:]*(-1.)**j
            if j==9:
                g[0]=0.
            ng=g/inner(g,g).sqrt().clamp_min(1.e-12)
            exact[0].add_(ng@tr(ng)/10.)
            exact[1].add_(tr(ng)@ng/10.)
            step,_=rule.update(z,g,.1,.1,.0002)
            if prior is None:
                earlier,_=ref.update(z,g,.1,.1,.0002)
                errors["first"]=max(errors["first"],mx(earlier-step))
            else:
                ell=.0002*(m*n)**.5
                ds=step-z
                r,e=rule.response(z)
                _,e1=rule.response(step)
                dl,dr=rule.read(ds)
                delta=2*inner(r,ds)+(dl.square().sum(-1)+dr.square().sum(-1))[:,None,None]
                errors["identity"]=max(errors["identity"],mx(delta-e1+e))
                errors["finite"]=max(errors["finite"],float(((e1-e)/ell**2-1).max()))
                errors["work"]=max(errors["work"],float(inner(g,ds).max()))
                errors["unit"]=max(errors["unit"],float((inner(ds,ds)/ell**2-1).max()))
            if j==9:
                assert torch.equal(step[0],z[0])
            z=step
        prior=rule.export(10)
        assert prior.numel()==b*2*(m+n)
        a,d,x,y=unpack(prior,m,n)
        for h,diag,line in zip(exact,[a,d],[x,y],strict=True):
            errors["diagonal"]=max(errors["diagonal"],mx(h.diagonal(dim1=-2,dim2=-1)-diag))
            residual=h-outer(line,line)
            errors["psd"]=max(errors["psd"],-float(torch.linalg.eigvalsh(residual).min()))
            if task==0:
                errors["rank_one"]=max(errors["rank_one"],mx(residual[2]),mx(residual[1]))
    assert all(x<(1.e-6 if k=="finite" else 1.e-8) for k,x in errors.items()),errors
    return errors


def signed_permutation(n):
    return torch.eye(n)[torch.randperm(n)]*(torch.randint(2,(n,))*2-1)


def symmetry(m,n,mode):
    p,q=signed_permutation(m),signed_permutation(n)
    z=torch.randn(2,m,n)
    v=p@z@q.T
    first=second=None
    err=0.
    for _ in range(3):
        left=Rule(z,mode,7,first)
        right=Rule(v,mode,7,second)
        for _ in range(7):
            g=torch.randn_like(z)
            z,_=left.update(z,g,.1,.1,.0002)
            v,_=right.update(v,p@g@q.T,.1,.1,.0002)
            err=max(err,mx(z-p.T@v@q))
        first,second=left.export(7),right.export(7)
    if mode!="unsigned":
        assert err<1.e-8,(m,n,mode,err)
    return err


def counterexample(mode):
    from torch.nn.functional import cross_entropy
    def one(x):
        w=nn.Parameter(torch.zeros(2,2))
        opt=MatrixOptimizer([w],mode)
        rows=[]
        for labels in ([1],[0,0,0,0]):
            for k in labels:
                opt.zero_grad()
                loss=cross_entropy((w@x).view(1,2),torch.tensor([k]))
                loss.backward()
                opt.step()
                rows.append(w.detach().clone())
            opt.finish_task()
        return torch.stack(rows)
    flip=torch.diag(torch.tensor([1.,-1.]))
    x=torch.ones(2)/2**.5
    d=mx(one(x)-one(flip@x)@flip)
    if mode!="unsigned":
        assert d<1.e-8
    return d


def lifecycle():
    net=nn.Sequential(nn.Linear(9,7),nn.Tanh(),nn.Linear(7,3))
    net[0].bias.requires_grad_(False)
    frozen=net[0].bias.detach().clone()
    opt=MatrixOptimizer(net.parameters())
    other=None
    error=0.
    for task in range(3):
        for j in range(6):
            x=torch.randn(8,9)
            y=torch.randint(3,(8,))
            def update(model,state):
                state.zero_grad()
                nn.functional.cross_entropy(model(x),y).backward()
                state.step()
            update(net,opt)
            if other is not None:
                update(other,second)
                error=max([error]+[mx(p.detach()-q.detach()) for p,q in
                                   zip(net.parameters(),other.parameters(),strict=True)])
            if (task,j) in ((1,2),(1,5)):
                other=copy.deepcopy(net)
                second=MatrixOptimizer(other.parameters())
                second.load_state_dict(copy.deepcopy(opt.state_dict()))
        opt.finish_task()
        if other is not None:
            second.finish_task()
        assert torch.equal(frozen,net[0].bias)
        assert all(list(s)==["profile"] for s in opt.state.values())
    assert error<1.e-8
    previous=opt.state[net[0].weight]["profile"]
    new=nn.Linear(7,3)
    opt.add_param_group(dict(params=new.parameters()))
    opt.zero_grad()
    new(torch.randn(4,7)).sum().backward()
    opt.step()
    assert opt._rules[new.weight].prior is None
    opt.finish_task()
    assert opt.state[net[0].weight]["profile"] is previous
    return dict(checkpoint_error=error,frozen=True,new_parameter_starts_empty=True,skipped_history_preserved=True)


def run():
    torch.manual_seed(cfg["seed"])
    a,b=torch.eye(2)
    assert torch.equal(merge(a,b),a)
    assert mx(merge(a,-a).abs()-a*2**.5)<1.e-12
    raw=[matrix(m,n) for m,n in cfg["test_cases"]]
    error={k:max(v[k] for v in raw) for k in raw[0]}
    result=dict(algebra=error,symmetry={},counterexample={},lifecycle=lifecycle())
    for mode in cfg["rules"]:
        torch.manual_seed(cfg["seed"])
        result["symmetry"][mode]=max(symmetry(m,n,mode) for m,n in cfg["test_cases"])
        result["counterexample"][mode]=counterexample(mode)
    (here/"checks.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)


if __name__=="__main__":
    run()
