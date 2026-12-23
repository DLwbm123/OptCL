"""Independent finite-dimensional checks and counterexamples. No training data."""
from pathlib import Path
import copy
import itertools
import json
import math
import signal
import sys

import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_random_response_v343.optimizer import ResponseMetric,gate,axes,certificate
from matrix_split_v230.optimizer import factors,descent,solve
from matrix_transfer_context_v265.optimizer import AdaptiveMetric

options=dict(prior=80,condition=True,coefficient=.5)
D=torch.float64


def diagonal(a,seed,adopt=True,enabled=True):
    p=torch.nn.Parameter(torch.zeros((8,8),dtype=D))
    opt=ResponseMetric([p],probe_seed=seed,adopt=adopt,enabled=enabled,**options)
    for _ in range(640):
        opt.zero_grad(set_to_none=True)
        loss=.5*(100*(p[0,0]-a)**2+.01*(p[1,1]-3.)**2)
        loss.backward()
        opt.step()
    d=p.detach().clone()
    active=opt.state[p]
    prefix=[]
    if enabled:
        prefix=(active["pulse_u"].abs().argmax(0)+1).tolist()
        assert prefix==([2,1] if a else [2])
    info=opt.finish_task()
    f,h=(opt.state[p][key] for key in ("left","right"))
    coef=factors(f,h,128,d)
    values=[]
    for i in range(2):
        mode=torch.zeros_like(d)
        mode[i,i]=1.
        values.append(dict(axis=i+1,position=float(d[i,i]),mass=float(f.double()[i].square().sum()),
                          relative=float(solve(mode,coef).norm())))
    extra=info["probes"][0] if enabled else {}
    return dict(a=a,seed=seed,adopt=int(adopt),enabled=int(enabled),prefix=prefix,axes=values,detail=extra)


def enumerate_bets():
    err=0.
    signs=torch.tensor(list(itertools.product([-1.,1.],repeat=6)),dtype=D)
    for _ in range(40):
        m=torch.randn(6,6,dtype=D)
        h=m.T@m
        q=torch.randn(6,dtype=D)
        a=.1+torch.rand(6,dtype=D)
        change=(signs*a)@h+q
        estimates=(signs*change/a).mean(0)
        err=max(err,float((estimates-h.diag()).abs().max()))
    assert err<1.e-12
    # A sharp null can depend on every earlier sign. This one also has highly unequal scales.
    log_values=[]
    history=torch.zeros(len(signs),dtype=D)
    total=history.clone()
    variation=history.clone()
    for i in range(signs.shape[1]):
        magnitude=(history/2).exp()*(.2+i/5)
        val=signs[:,i]*magnitude
        total+=val
        variation+=val.square()
        history+=signs[:,i]
        e,_,_,_=gate(torch.ones_like(total),total,torch.ones_like(total),variation)
        log_values.append(float(e.exp().mean()))
    assert max(log_values)<=1.+1.e-12
    return dict(quadratics=40,assignments=len(signs),max_error=err,null_means=log_values)


def dense_check():
    gap=bound_excess=violation=0.
    count=0
    for m,n in ((8,4),(3,8),(1,5),(8,8)):
        for i in range(24):
            u,v=axes(torch.randn(m,n,dtype=D),8)
            k=u.size(1)
            f,h=u*torch.rand(k,dtype=D),v*torch.rand(k,dtype=D)
            w=torch.randn(m,n,dtype=D)
            p,g=[torch.randn_like(w) for _ in range(2)]
            if i%6==1:
                g.zero_()
            if i%6==2:
                p.zero_()
            c=factors(f,h,128,w)
            x,cost=descent(p,g,c)
            a=.5*torch.minimum(x.norm()/math.sqrt(k),(-(x*g).sum()).clamp_min(0.)/
                               ((g@v)*u).sum(0).abs().sum().clamp_min(1.e-30))
            z=(u*(a*torch.randn(k,dtype=D).sign()))@v.T
            violation=max(violation,float(((x+z)*g).sum()-.5*(g*x).sum()),float(z.norm()-.5*x.norm()))
            mtx=torch.eye(m*n,dtype=D)+128.*(torch.kron(f@f.T,torch.eye(n,dtype=D))
                                            +torch.kron(torch.eye(m,dtype=D),h@h.T))
            y,b=torch.linalg.solve(mtx,torch.stack([(p.flatten()+mtx@z.flatten()),g.flatten()],1)).T
            exact=y-b*((y@g.flatten()).clamp_min(0.)/(b@g.flatten()).clamp_min(1.e-30))
            gap=max(gap,float((exact-(x+z).flatten()).norm()))
            for noise in (0.,1.e-4,.02):
                xx=x+noise*torch.randn_like(x)
                if not p.norm():
                    xx=x
                cert=certificate(w,g,p,xx,z,cost,{'left':f,'right':h,'coeffs':c},{'penalty':128.})[0]
                error=(exact-((w+(xx+z))-w).flatten()).norm()
                bound_excess=max(bound_excess,float(error-cert*p.norm()))
                count+=1
    assert max(gap,bound_excess,violation)<1.e-10
    return dict(checks=count,step_gap=gap,bound_excess=bound_excess,violation=violation)


def replay():
    steps=reloads=0
    p=torch.nn.Parameter(torch.zeros(16,12))
    q=torch.nn.Parameter(p.detach().clone())
    r=torch.nn.Parameter(p.detach().clone())
    opt=ResponseMetric([p],**options)
    alt=ResponseMetric([q],**options)
    fixed=AdaptiveMetric([r],**options)
    for n in (48,240,160):
        randoms=[]
        for t in range(n):
            g=torch.randn_like(p)
            if t in (74,117):
                g.zero_()
            p.grad=q.grad=r.grad=g
            before=torch.random.get_rng_state()
            for method in (opt,alt,fixed):
                method.step()
            assert torch.equal(before,torch.random.get_rng_state())
            assert torch.equal(p,q)
            if n==48 or (n==240 and t<64):
                assert torch.equal(p,r)
            if t==65:
                randoms.append(opt.state[p]['pulse_sign'].tolist())
            if t in (26,64,69,130):
                state=copy.deepcopy(alt.state_dict())
                alt=ResponseMetric([q],**options)
                alt.load_state_dict(state)
                reloads+=1
            steps+=1
        a=opt.finish_task()
        b=alt.finish_task()
        fixed.finish_task()
        assert a["history_bytes"]==b["history_bytes"]
        assert all(torch.equal(opt.state[p][s],alt.state[q][s]) for s in ("left","right"))
        assert all(not k.startswith("pulse_") for k in opt.state[p])
        if n==48:
            assert not a['probes']
    return dict(steps=steps,reloads=reloads)


def main():
    torch.manual_seed(8043)
    torch.set_num_threads(1)
    report=dict(exact=enumerate_bets(),certificate=dense_check(),continuity=replay(),cases=[])
    for a in (0.,.0014):
        for seed in range(409,413):
            observed=diagonal(a,seed)
            sham=diagonal(a,seed,adopt=False)
            assert [u["position"] for u in observed["axes"]]==[u["position"] for u in sham["axes"]]
            assert observed['detail']['slope']==sham['detail']['slope']
            report['cases'].extend([sham,observed])
            print(a,seed,observed['prefix'],[round(v,4) for v in observed['detail']['slope']],
                  [round(v,2) for v in observed['detail']['evidence']],observed['detail']['selected'],
                  [round(x['mass'],6) for x in observed['axes']])
        report['cases'].append(diagonal(a,409,adopt=False,enabled=False))
    print({k:v for k,v in report.items() if k!='cases'})
    (here/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    signal.alarm(150)
    main()
