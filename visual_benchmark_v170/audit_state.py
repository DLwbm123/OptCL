"""Read-only invariant audit, plus a separate accumulator for failed runs."""
import math
import sys
import torch
from stepper import Update
from backend import flat,tr


class Boundary(Update):
    @torch.no_grad()
    def signatures(self):
        raw=super().signatures()
        exact=[]
        labels=[]
        scales=[]
        states=[]

        def append(kind,z,v):
            states.append(z)
            exact.append(z.double()-v)
            scales.append(torch.maximum(z.abs().amax(),v.abs().amax()))
            labels.append([i,kind])

        for i,ps in enumerate(self.groups):
            w=torch.stack([flat(p).double() for p in ps])
            _,y,t,_,_=self.history[i]
            append("history",t,tr(y.double())@w)
            append("right",self.debt[i],w@self.v[i].double())
            if self.coords:
                l,f,_=self.coords[i]
                append("left",f,tr(l.double())@w.unsqueeze(0))
        for i,(p,n) in enumerate(self.fresh,len(self.groups)):
            append("fresh",self.debt[i],p[-n:].double()@self.v[i].double())
        assert len(raw)==len(exact)
        if not hasattr(self,"raw_start"):
            self.raw_start=raw
            self.labels=labels
            self.entry=scales
        else:
            assert labels==self.labels
            a=torch.stack([(x-y).abs().amax().double() for x,y in zip(raw,self.raw_start,strict=True)])
            b=torch.stack([(x-y).abs().amax() for x,y in zip(exact,self.sig,strict=True)])
            c=torch.stack([torch.maximum(x,y) for x,y in zip(scales,self.entry,strict=True)])
            d=torch.stack([((x.double()-u.double())-(y-v)).abs().amax()
                           for x,u,y,v in zip(raw,self.raw_start,exact,self.sig,strict=True)])
            table=torch.stack((a,b,c,d),1).tolist()
            assert all(math.isfinite(q) for z in table for q in z)
            self.residual=dict(raw=max(z[0] for z in table),checked=max(z[1] for z in table),
                               components=[label+values for label,values in zip(labels,table,strict=True)])
            peak=max(self.residual["components"],key=lambda z:max(z[2],z[3]))
            print("residual",self.stage+1,*peak,file=sys.__stdout__,flush=True)
            checked=max(self.residual["components"],key=lambda z:z[3])
            print("checked",self.stage+1,*checked,file=sys.__stdout__,flush=True)
            if self.fresh and hasattr(self,"totals"):
                err=torch.stack([(self.totals[id(z)]-z.double()+finish-start).abs().amax()
                                 for z,finish,start in zip(states,exact,self.sig,strict=True)])
                self.residual["independent_sum_error"]=err.amax().item()
                assert math.isfinite(self.residual["independent_sum_error"])
                print("sum_error",self.stage+1,self.residual["independent_sum_error"],
                      file=sys.__stdout__,flush=True)
        return exact

    def verify(self,n):
        report=super().verify(n)
        if self.stage:
            assert self.residual["checked"]==report["signature"]
            report["boundary_precision"]=self.residual
        return report


class Accurate(Boundary):
    """Keep the running sum in FP64 and expose FP32 views of its rounded values."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.totals={}
        if self.stage:
            values=self.debt+[t[2] for t in self.history]+[t[1] for t in self.coords]
            assert len(values)==3*len(self.groups)+len(self.fresh)
            assert all(x.dtype==torch.float32 and not x.requires_grad for x in values)
            self.totals={id(x):x.double() for x in values}
            assert len(self.totals)==len(values)

    def accumulate(self,state,increment):
        total=self.totals[id(state)]
        total.add_(increment)
        state.copy_(total)

    def verify(self,n):
        report=super().verify(n)
        report["accumulation_bits"]=64
        report["temporary_bytes"]=sum(z.numel()*z.element_size() for z in self.totals.values())
        return report


class Observed(Accurate):
    """Collect a parallel FP64 sum without using it to change any FP32 update."""
    def accumulate(self,state,increment):
        self.totals[id(state)].add_(increment)
        state.add_(increment)

    def verify(self,n):
        report=super().verify(n)
        report["accumulation_bits"]=32
        report["observer_only"]=True
        return report
