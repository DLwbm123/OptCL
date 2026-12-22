"""Coupled matrix/vector steps in a chart learned from aggregate gradient moments."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_response_sphere_v300.optimizer import AdaptiveMetric,pairing,join
from matrix_split_v230.optimizer import solve,soften


def inner(x,y):
    return (x*y).sum()


def basis(a):
    # Thin left singular vectors, with no additional truncation of the old rank.
    val,rot=torch.linalg.eigh(a.T@a)
    val=val.clamp_min(0.)
    cols=(a@rot)/val.sqrt().clamp_min(1.e-30)
    valid=val>val.max()*1.e-13
    return cols*valid,val*valid


def factor(left,right,q):
    u,l=basis(left.double())
    v,r=basis(torch.cat([right.double(),q.double()[:,None]],dim=1))
    l,r=l[:,None],r[None,:]
    a,b=1./(1.+l)-1.,1./(1.+r)-1.
    return u,v,a,b,1./(1.+l+r)-1.-a-b


def metric(x,l,r,q):
    return x+l@(l.T@x)+(x@r)@r.T+(x@q)[:,None]*q


def proxima(p,u,g,b,q,coeff):
    h=g-b[:,None]*q
    raw=solve(p,coeff)
    n=solve(h,coeff)
    dual=(inner(h,raw)+b@u).clamp_min(0.)/(inner(h,n)+b@b).clamp_min(1.e-30)
    x=raw-dual*n
    y=u-dual*b
    return x,y-x@q,dual


def certify(x,v,p,u,g,b,q,l,r,dual):
    # Evaluate after both writes. Project only to bound the distance to feasibility.
    y=v+x@q
    h=g-b[:,None]*q
    dot=inner(h,x)+b@y
    norm=(h.square().sum()+b.square().sum()).sqrt()
    a=dot.clamp_min(0.)/norm.square().clamp_min(1.e-30)
    z=x-a*h
    w=y-a*b
    residual=join(metric(z,l,r,q)-p+dual*h,w-u+dual*b).norm()
    comp=dual*(-(inner(h,z)+b@w)).clamp_min(0.)
    scale=join(p,u).norm().clamp_min(1.e-24)
    bound=(a*norm+.5*(residual+(residual.square()+4.*comp).sqrt()))/scale
    uphill=(inner(g,x)+b@v).clamp_min(0.)/(join(g,b).norm()*scale).clamp_min(1.e-30)
    excess=(join(x,v).norm()/scale-math.sqrt(2.)).clamp_min(0.)
    charge=(join(x,y).norm().square()+(l.T@x).norm().square()+
            (x@r).norm().square()+(x@q).norm().square()).sqrt()/scale
    return torch.stack([bound,uphill,excess,(charge-1.).clamp_min(0.)])


def fit(c,f,e):
    # Held-out objective on the two folds, using the other fold's coefficient.
    parts=c/f[:,None].clamp_min(1.e-30)
    v=parts.flip(0)
    pooled=c.sum(0)/f.sum().clamp_min(1.e-30)
    direct=e-2.*inner(c,v)+(f*v.square().sum(1)).sum()
    diff=(parts[0]-parts[1]).square().sum()
    pooled_error=e-(pooled@c.sum(0))
    held=pooled_error+(f.sum()-f.prod()/f.sum().clamp_min(1.e-30))*diff
    err=(held-direct).abs()/(held.abs()+e).clamp_min(1.e-30)
    return pooled,pooled_error,held,err


class AffineChart(AdaptiveMetric):
    fields=("count","accept","active","old_sq","new_sq","old_vector_sq","new_vector_sq",
            "old_work","new_work","coupling","response","vector_relief",
            "peak_error","peak_uphill","peak_radius","peak_charge","peak_rejected")

    def __init__(self,params,lr=.1,*,chart_tol=.005,**opts):
        if not 0.<chart_tol<1.:
            raise ValueError("bad chart tolerance")
        super().__init__(params,lr,**opts)
        for cfg in self.param_groups:
            cfg.update(chart_tol=chart_tol)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        for s in self.state.values():
            for key in ("left","right"):
                if key in s:
                    s[key]=s[key].float()
            # Rebuild the solve once. The default loader casts nested tensors.
            if "coeff_chart" in s:
                self._rebuild(s)

    @staticmethod
    def _rebuild(s):
        t=math.sqrt(s["price_chart"])
        l=s["left"].double()*t
        r=s["right"].double()*t
        s["coeff_chart"]=(*factor(l,r,s["chart"]),l,r)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        cfg=next(group for group in self.param_groups if any(x is p for x in group["params"]))
        if any(x is p for x,_ in pairing(cfg)) and float(s["scale"])>.5:
            m,n=s["entry"].shape
            s.update(folds=p.new_zeros(2,n),mass_b=p.new_zeros(2),support=p.new_zeros(5))
            if "chart" in s:
                s.update(price_chart=cfg["penalty"],moment_b=p.new_zeros(m),
                         usage=p.new_zeros(len(self.fields)))
                self._rebuild(s)

    def _kernel(self,active):
        live={p for p,cfg in active}
        used=set()
        self._pairs={}
        for cfg in self.param_groups:
            for p,b in pairing(cfg):
                if p in live and b in live and "folds" in self.state[p]:
                    s=self.state[p]
                    self._pairs[id(s)]=b
                    if "chart" in s:
                        used.add(b)
        try:
            super()._kernel([(p,cfg) for p,cfg in active if p not in used])
        finally:
            self._pairs=None

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=super()._local(w,g,h,radius,s,cfg)
        v=self._pairs.get(id(s))
        if v is None:
            if "moment_b" in s:
                s["moment_b"].mul_(cfg["beta"])
            return p,d,cost
        b=v.grad
        i=s["support"][0].remainder(2.)
        mask=torch.stack([1.-i,i])
        s["folds"].add_(mask[:,None]*(b@g)[None,:])
        s["mass_b"].add_(mask*b.square().sum())
        s["support"].add_(torch.stack([g.new_ones(()),g.sum(0).square().sum(),
                                       g.square().sum(),b.sum().square(),b.square().sum()]))
        if "chart" not in s:
            return p,d,cost
        vec=self.state[v]
        rel=cfg["vector_factor"] if vec.get("previous",False) else 1.
        rate=-.6823278038280193*cfg["lr"]*rel
        base=torch.add(v,b*vec["scale"],alpha=rate)
        u=(b.double()*vec["scale"].double())*rate
        beta=cfg["beta"]
        s["moment_b"].lerp_(b,1.-beta)
        drive=h-torch.lerp(b,s["moment_b"],beta)[:,None]*s["chart"]
        prop=-radius*s["scale"]*soften(drive,cfg["iterations"])
        q=s["chart"].double()
        *coeff,l,r=s["coeff_chart"]
        x,y,dual=proxima(prop.double(),u,g.double(),b.double(),q,coeff)
        raw=x.to(w)
        value=v+y.to(v)
        actual=((w+raw)-w).double()
        delta=(value-v).double()
        peaks=certify(actual,delta,prop.double(),u,g.double(),b.double(),q,l,r,dual)
        valid=(torch.isfinite(peaks).all() & (peaks[0]<=cfg["chart_tol"]) & (peaks[1:]<=.001).all())
        step=torch.where(valid,raw,d)
        before=join(w+d-w,base-v).double()
        end=torch.where(valid,join(actual,delta),before)
        grad=join(g,b).double()
        buf=s["usage"]
        note=torch.stack([torch.ones_like(dual),valid,valid&(dual>0.),before.square().sum(),
                          end.square().sum(),before[:,-1].square().sum(),end[:,-1].square().sum(),
                          -inner(grad,before),-inner(grad,end),(end[:,:-1]@q).norm(),
                          (end[:,-1]+end[:,:-1]@q).norm(),end[:,-1].norm()])
        buf[:12].add_(note.to(buf))
        worst=torch.cat([torch.where(valid,peaks,0.),torch.where(valid,0.,peaks[:1])])
        buf[12:].copy_(torch.maximum(buf[12:],worst.to(buf)))
        v.copy_(torch.where(valid,value,base))
        vec["audit"][0].add_(1.)
        return p,step,cost

    @torch.no_grad()
    def finish_task(self):
        keep,seen,rows=[],[],[]
        idx=-1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state.get(p,{})
                if "audit" not in s or p.ndim<2:
                    continue
                idx+=1
                if "folds" not in s:
                    continue
                t,z,e,h,f=s["support"].double()
                q,fit_e,held,err=fit(s["folds"].double(),s["mass_b"].double(),e)
                # Retain the latest trusted direction if the new folds fail their checks.
                trusted=bool(t>=4 and (s["mass_b"]>1.e-20).all() and e>0. and
                             h<=cfg["threshold"]*f and z<=cfg["threshold"]*e and
                             0.<=held<e and err<=1.e-6)
                last=s.get("chart")
                if trusted or last is not None:
                    keep.append((p,q.to(p) if trusted else last))
                seen.append([idx,float(t),float(z),float(e),float(h),float(f),float(q.norm()),
                             float(fit_e),float(held),float(err),int(trusted),int(last is not None)])
                if "usage" in s:
                    rows.append([idx,*s["usage"].tolist()])
        out=super().finish_task()
        for p,x in keep:
            self.state[p]["chart"]=x
        extra=sum(x.nbytes for _,x in keep)
        out["history_bytes"]+=extra
        out.update(chart=rows,chart_fields=["index",*self.fields],chart_bytes=extra,fit=seen,
                   fit_fields=["index","steps","common","energy","bsum","bsq",
                               "length","fit","held","error","trusted","used"])
        return out
