"""Safeguard the actual transfer optimum using additional training-only probes."""
import torch
import numpy as np
from domain import capture,contrast,regress,factor
from pacs_relative_v79.budget import Budget


def point(t,mid):
    if t<=.5:
        return 2*t*mid
    return mid+(2*t-1.)*(1.-mid)


def search(mid,measure,low,high,reference=None):
    f0,_=low
    f1,end=high
    h1=end if reference is None else reference
    path=[]
    if f0-f1<=1.e-12*max(f0,1.e-20) or h1<=1.e-20:
        return mid,dict(weak=True,a=mid.tolist())
    def add(t,f,h):
        new=(f-f1)/(f0-f1)
        old=h/h1
        path.append(dict(t=t,new=new,old=old,value=max(new,old)))
        return new-old
    left,right=0.,1.
    for _ in range(5):
        t=(left+right)/2
        diff=add(t,*measure(t,point(t,mid)))
        if diff>0.:
            left=t
        else:
            right=t
    add(0.,f0,0.)
    add(1.,f1,end)
    best=min(path,key=lambda r:r["value"])
    a=point(best["t"],mid)
    return a,dict(weak=False,path=path,parameter=best["t"],a=a.tolist(),
                  loss=best["value"],base=path[0]["value"],f0=f0,f1=f1,h1=h1)


def objective(x,target,w0,x0,history):
    e=target-contrast(x@w0)
    b=regress(x,factor(x,history),e)
    current=float((e*(e-x@b)).sum())
    old=float(contrast((x-x0)@w0).square().sum())
    return current,old,b


class Exact:
    def __init__(self,rule):
        self.rule=rule

    def pricing(self,ctl,full,target):
        def price(x):
            return objective(x,target,ctl.w0,ctl.x,ctl.history)
        return price,None,{}

    @torch.no_grad()
    def deploy(self,ctl,previous):
        cache={id(p):v for p,v in zip(ctl.model.parameters(),previous)}
        full,target=capture(ctl.model,ctl.data,ctl.pair)
        xmid,approx=ctl.commit(allocator=Budget("relative" if self.rule=="path" else "half"))
        mid=np.asarray(approx["a"])
        def set_body(a):
            for p,p0,j in ctl.body:
                p.copy_(cache[id(p)]).lerp_(p0,1.-float(a[j]))
        price,reference,diagnostic=self.pricing(ctl,full,target)
        def probe(t,a):
            if t==.5:
                x=xmid
            else:
                set_body(a)
                x,_=capture(ctl.model,ctl.data,ctl.pair)
            return price(x)[:2]
        a,log=search(mid,probe,price(ctl.x)[:2],price(full)[:2],reference)
        log.update(diagnostic)
        set_body(a)
        x,_=capture(ctl.model,ctl.data,ctl.pair)
        f,h,b=price(x)
        w=ctl.w0+b
        fc=ctl.model.head.fc[0]
        fc.weight.copy_(w[:-1].T)
        fc.bias.copy_(w[-1])
        if not log["weak"]:
            check=max((f-log["f1"])/(log["f0"]-log["f1"]),h/log["h1"])
            assert abs(check-log["loss"])<1.e-6
            assert log["loss"]<=log["base"] and log["loss"]<=1.+1.e-8
        log["initial"]=approx
        log["fit"]=float((target-contrast(x@ctl.w0)-x@b).norm()/target.norm().clamp_min(1.e-12))
        return log
