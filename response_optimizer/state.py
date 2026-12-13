"""One-off correction of the pre-existing first moment at a parameter write."""
import torch
from .carryover import project,join,scalars,total,factors


@torch.no_grad()
def revise(opt,blocks,proposals,fractions,mode):
    if mode not in ("project","select","scale","reset","distance"):
        raise ValueError(mode)
    assert len(opt.param_groups)==1 and len(blocks)==len(fractions)==len(proposals)
    opts=opt.param_groups[0]
    assert not opts.get("maximize",False) and opts["weight_decay"]==0 and not opts["amsgrad"]
    t=int(opt.state[blocks[0][0]]["step"])
    e=factors(t,1,opts["lr"],opts["betas"],opts["eps"])[1]
    scores=[]
    for params,proposal,a in zip(blocks,proposals,fractions):
        old=[opt.state[p]["exp_avg"] for p in params]
        sq=[opt.state[p]["exp_avg_sq"] for p in params]
        ages=[opt.state[p]["step"] for p in params]
        fixed=params+sq+ages
        versions=[w._version for w in fixed]
        r=proposal-join(params)
        s=join(sq).sqrt_().add_(e)
        m=join(old)
        u=-m/s
        if mode in ("project","distance"):
            z,aux=project(u,r,a)
            cost=aux["cost"]
            if mode=="distance":
                z=u*(1.-(cost/total(u.square()).clamp_min(1.e-300)).sqrt().clamp(0.,1.))
        elif mode=="select":
            z=torch.where(r*u>0.,u*a,u)
        elif mode=="scale":
            z=u*a
        else:
            z=torch.zeros_like(u)
        new=torch.where(z==u,m,-s*z)
        parts=new.split([p.numel() for p in params])
        torch._foreach_copy_(old,[x.view_as(p) for x,p in zip(parts,params)])
        assert versions==[w._version for w in fixed]
        actual=-join(old)/s
        pre=r*u
        upper=total(pre.clamp_min(0.))
        after=total((r*actual).clamp_min(0.))
        power=total(u.square())
        spent=total((actual-u).square())
        wanted=cost if mode=="distance" else total((z-u).square())
        little=power.clamp_min(1.e-300)
        scores.append(dict(energy=power,upper=upper,used=after,cost=spent,
                           cost_error=(spent-wanted).abs()/little,
                           selective=total(torch.where(pre>0.,u.square(),0.))*(1.-a)**2,
                           cap_error=(after-a*upper).abs()/upper.clamp_min(1.e-300),
                           unchanged_error=total(torch.where(pre<=0.,(actual-u).square(),0.))/little,
                           write_error=(total((actual-z).square())/little).sqrt()))
    rows=scalars(scores)
    for row,a in zip(rows,fractions):
        row.update(step=t,fraction=float(a))
    return rows
