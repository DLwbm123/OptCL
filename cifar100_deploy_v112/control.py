"""Change only the temporary deployment, preserving the original long-term optimizer path."""
import torch
from torch.nn import functional as F
from response_optimizer.portfolio import build
from response_optimizer.temporal import DualStep
from response_optimizer.step import transfer
from moments import Risk
from allocation import Allocation


@torch.enable_grad()
def derivatives(model,params,loader,features,gradients):
    model.eval()
    buckets=[[torch.zeros_like(p) for p in params] for _ in gradients]
    counter=0
    output=[]
    missed=features.new_zeros((),dtype=torch.long)
    handle=model.fc.register_forward_pre_hook(lambda layer,args:output.append(args[0]))
    try:
        for x,_ in loader():
            end=counter+len(x)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda):
                model(x)
            feat=output.pop()
            missed+=(feat.detach().float()!=features[counter:end]).sum()
            z=F.normalize(feat.double(),dim=1)
            for i,(grad,acc) in enumerate(zip(gradients,buckets)):
                ys=torch.autograd.grad(z,params,grad_outputs=grad[counter:end],
                                       retain_graph=i+1<len(buckets))
                for a,g in zip(acc,ys):
                    a.add_(g)
            counter=end
    finally:
        handle.remove()
    if counter!=len(features) or output:
        raise RuntimeError("inconsistent current features")
    return [torch.cat([v.flatten() for v in b]) for b in buckets],int(missed)


class Paired(DualStep):
    def finish(self,*args):
        x,log=super().finish(*args)
        self.log=log
        return x,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        live=super().activate(s,slow,measure)
        if len(self.model.fc.weight)==10:
            return live
        if not 0.<s<=1.:
            raise ValueError("no temporary endpoint to steer")
        risk=Risk(self.base,self.x,self.labels)
        initial,gradients=risk.differentiate(live,detach=self.mode=="detached")
        order=[[i for i,(_,_,b) in enumerate(self.anchor) if b==j] for j in range(3)]
        params=[self.anchor[i][0] for ids in order for i in ids]
        sizes=[sum(self.anchor[i][0].numel() for i in ids) for ids in order]
        gradients,missed=derivatives(self.model,params,self.loader,live,gradients)
        def actual():
            return [torch.cat([(self.anchor[i][0].double()-self.accepted[i].double()).flatten()
                              for i in ids]) for ids in order]
        reference=actual()
        solver=Allocation(reference,*(g.split(sizes) for g in gradients))
        del gradients
        full_norm=sum(u.square().sum() for u in reference).sqrt()
        def place(values):
            for ids,group in zip(order,values):
                pieces=group.split([self.anchor[i][0].numel() for i in ids])
                for i,v in zip(ids,pieces):
                    p=self.anchor[i][0]
                    p.copy_(self.accepted[i].double()+v.view_as(p))
            return measure()
        def evaluate(choice,mirror=False):
            trial=solver.move(choice,mirror)
            x=place(trial)
            change=actual()
            move=(sum((a-b).square().sum() for a,b in zip(change,reference)).sqrt()/full_norm)
            cast=(sum((a-b).square().sum() for a,b in zip(change,trial)).sqrt()/full_norm)
            radius=max((a.norm()-b.norm()).abs()/full_norm for a,b in zip(trial,reference))
            report=dict(risk=risk.evaluate(x),angle_step=float(move),
                        rounding=float(cast),radius=float(radius))
            return x,report
        log=dict(before=initial,vjp_mismatch=missed,tries=[],accepted=0)
        for i in range(4):
            tau=(s/(1.+s))*(.5**i)
            choice,info=solver.solve(tau,self.mode)
            out,metric=evaluate(choice)
            log["tries"].append(dict(**info,**metric))
            a,b=metric["risk"]
            if self.mode=="blind" or (b<initial[1] and (a<initial[0] or self.mode=="recent")):
                log["accepted"]=i+1
                if self.mode=="mirror":
                    out,mirror=evaluate(choice,True)
                    log["mirror"]=mirror
                    metric=mirror
                log["after"]=metric["risk"]
                log["angle_step"]=metric["angle_step"]
                break
        if not log["accepted"]:
            for q,(p,p0,j) in zip(self.q,self.anchor):
                p.copy_(q).lerp_(p0,(1.-s)*(1.-self.a[j]))
            assert all(torch.equal(a,b) for a,b in zip(actual(),reference))
            log.update(after=initial,angle_step=0.)
            out=live
        else:
            w,b=transfer(out,self.target)
            self.model.fc.weight[-10:].copy_(w)
            self.model.fc.bias[-10:].copy_(b)
        self.log["deploy"]=log
        return out


def factory(seq,model,panel,ids,base,arm):
    if arm not in ("joint","equal","blind","recent","mirror","detached"):
        return build(seq,arm,model,panel)
    step=Paired(model,panel,lambda:seq.train.batches(ids))
    step.base=base
    step.mode=arm
    step.labels=seq.lut[seq.train.y[ids]]
    return step
