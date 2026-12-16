"""CPU tests against direct derivatives and dense spectra. No data access."""
import json
from pathlib import Path
import torch
import geometry as geom
import anchors
from update import Operator


def run():
    torch.set_num_threads(1)
    torch.manual_seed(91722)
    torch.use_deterministic_algorithms(True)
    conf=json.loads(Path("plan.json").read_text())
    report={}
    dtype=torch.float64
    rand=lambda *shape:torch.randn(*shape,dtype=dtype)
    poly=geom.Metric("cpu",dtype)
    eta,penalty=conf["rate"],conf["penalty"]
    rho=penalty/(1+penalty)
    maximum=0.
    for count in [1,2,9,44,543]:
        for _ in range(80):
            energy=rand(count).square()
            d=rand(count).square()
            c=(energy*d).sqrt()*torch.rand(count,dtype=dtype)
            c[::3]=0.
            d[::3]=0.
            total=energy.sum()*(1+torch.rand((),dtype=dtype))
            a,s=geom.multiplier(total,energy,c,d,rho)
            lo,hi=1.,1+penalty
            for k in range(60):
                x=.5*(lo+hi)
                v=x*(total-rho*energy.sum())+rho*(c*(x*c/d.clamp_min(1e-80)).clamp_max(1)).sum()
                if v<total:
                    lo=x
                else:
                    hi=x
            maximum=max(maximum,abs(float(a)-hi))
    assert maximum<1e-10
    report["multiplier_400_cases"]=maximum
    errors=[]
    for mode in ["zero","first","small","large","real","unsigned"]:
        parts=[]
        data=[]
        for b,m,n,r in [(3,6,8,2),(1,4,10,3)]:
            w,g=rand(b,m,n),rand(b,m,n)
            if mode=="zero":
                g.zero_()
            offset={"first":0.,"small":1e-4,"large":30.}.get(mode,1.)
            start=w-offset*g
            if mode=="real":
                start=rand(b,m,n)
            mem,_=anchors.store(start,anchors.probes(rand(b,m,n),r,87),None,r,87,False)
            left,right=anchors.normalize(mem)
            u,jl,wl=left
            v,jr,wr=right
            raw=poly(g)
            pin,k=geom.pinch(raw,u)
            eig=torch.linalg.eigvalsh(pin)
            assert eig.min()>0 and eig.max()<1+1e-11
            eye=torch.eye(m,dtype=dtype)
            proj=u@geom.tr(u)
            dense=proj@raw@proj+(eye-proj)@raw@(eye-proj)
            assert torch.allclose(pin,dense,rtol=1e-12,atol=1e-12)
            parts.append(geom.prepare(g,w,(left,right),raw,eta,mode!="unsigned"))
            data.append((g,w,dense,left,right))
        steps,obs,total=geom.solve(parts,penalty)
        if mode=="zero":
            assert all(x.abs().amax()==0 for x in steps)
        if mode=="first":
            assert abs(float(obs[1]-1/(1-rho*obs[0])))<1e-12
        # KKT of the original problem in the full ambient space with independent
        # optimal box variables computed for the returned X, not from alpha.
        work=0.
        for x,(g,w,mat,left,right) in zip(steps,data,strict=True):
            u,jl,wl=left
            v,jr,wr=right
            pr=torch.eye(w.shape[-1],dtype=dtype)-v@geom.tr(v)
            lm=geom.tr(u)@mat@u
            qi=torch.linalg.inv(mat)
            li=torch.linalg.inv(lm)
            h1=(w@v-jr)*wr
            h2=(geom.tr(u)@w-geom.tr(jl))@pr*geom.tr(wl)
            def box(y,h,k):
                if mode=="unsigned":
                    return 0.
                return (-geom.inner(y,h)/geom.inner(h,k@h).clamp_min(1e-80)).clamp(0.,1.)
            a=x@v
            b=geom.tr(u)@x@pr
            r1=qi@a+box(a,h1,mat)*h1
            r2=li@b+box(b,h2,lm)*h2
            grad=qi@x+penalty*(r1@geom.tr(v)+u@r2@pr)+obs[1]*eta*g
            work+=float(-eta*(x*g).sum())
            errors.append(float(grad.abs().amax()))
        errors.append(abs(work-total.item()))
    assert max(errors)<1e-9
    report["dense_kkt_and_work"]=max(errors)

    net=torch.nn.Sequential(torch.nn.Conv2d(3,8,3),torch.nn.Linear(10,6),torch.nn.Linear(6,10))
    bank=None
    sizes=[]
    errors=[]
    for stage in range(12):
        op=Operator(net,stage,317,"signed",bank,conf,True)
        for i in range(8):
            for p in net.parameters():
                p.grad=torch.randn_like(p)
            op.step()
        bank,stats=op.finish()
        sizes.append(bank.nbytes)
        errors.append(stats["merge_error"])
    assert len(set(sizes))==1
    report.update(bytes_after_each_exit=sizes,max_merge_residual=max(errors))
    # At nominal training precision, test short-side dimensions in the backbone.
    p32=geom.Metric("cpu",torch.float32)
    spectra=[]
    for m in (10,27,64,128,256,512):
        g=torch.randn(2,m,2*m)
        g[1,0]*=m**.5
        approx=p32(g)
        vals,basis=torch.linalg.eigh(g.double()@geom.tr(g.double()))
        weights=geom.cubic(m*vals/vals.sum(-1,keepdim=True))
        exact=(basis*weights[:,None,:])@geom.tr(basis)
        err=geom.inner((approx-exact)@g.double(),(approx-exact)@g.double())
        den=geom.inner(exact@g.double(),exact@g.double())
        a=torch.linalg.eigvalsh(approx.double())
        assert a.min()>0 and a.max()<1.0001
        spectra.append(dict(short=m,minimum=float(a.min()),maximum=float(a.max()),
                            relative_error=(err/den).sqrt().flatten().tolist()))
    report["spectra"]=spectra
    return report


if __name__=="__main__":
    result=run()
    print(json.dumps(result,indent=2,allow_nan=False))
