"""Whole-state forks for decoupling rotation increments and optimizer memory."""
import math
import torch


def flat(values):
    return torch.cat([p.detach().reshape(-1) for p in values])


@torch.no_grad()
def write(params,vector):
    pieces=vector.split([p.numel() for p in params])
    for x,p in zip(pieces,params):
        p.copy_(x.view_as(p))


def state(ps,opt,step):
    assert all(int(opt.state[p]["step"])==step for p in ps)
    return (flat(ps),flat([opt.state[p]["exp_avg"] for p in ps]),
            flat([opt.state[p]["exp_avg_sq"] for p in ps]))


@torch.no_grad()
def restore(ps,opt,s,step):
    write(ps,s[0])
    # Adam (no capturable or fused flag) owns a scalar CPU step for each parameter.
    i=0
    for p in ps:
        fields=[x[i:i+p.numel()].view_as(p).clone() for x in s[1:]]
        opt.state[p]=dict(step=torch.tensor(float(step),device="cpu"),
                          exp_avg=fields[0],exp_avg_sq=fields[1])
        i+=p.numel()
    assert i==s[0].numel()


def mix(code,ref,hist):
    return tuple((ref,hist)[int(x)][j] for j,x in enumerate(code))


def features(ref,hist,correction,step,group):
    assert group["weight_decay"]==0 and not group.get("amsgrad",False)
    b1,b2=group["betas"]
    k=-group["lr"]/(1-b1**step)
    m0,m1=ref[1].double(),hist[1].double()
    r0,r1=[((s[2].double()/(1-b2**step)).sqrt()+group["eps"]).reciprocal()
           for s in (ref,hist)]
    m=k*(m1-m0)*(r0+r1)/2
    v=k*(r1-r0)*(m0+m1)/2
    raw=k*(m1*r1-m0*r0)
    residual=float((m+v-raw).norm()/raw.norm().clamp_min(1.e-30))
    assert residual<1.e-10
    return [hist[0].double()-ref[0],correction,m,v],residual


def gram(vectors):
    # Accumulate each inner product in double, keeping single-precision states as-is.
    x=torch.stack([v.double() for v in vectors])
    g=x@x.T
    assert torch.isfinite(g).all()
    return g.cpu().tolist()


def observe(s,base,direction,mask,anchor):
    d=s[0].double()-base[0]
    n=d.norm()
    r=direction.double()
    refsize=r.norm()
    power=refsize.square().clamp_min(1e-40)
    a=d@r
    return dict(norm=float(n),projection=float(a/power),
                cosine=float(a/(refsize*n).clamp_min(1e-40)),
                matrix=float((d*mask).norm()),path=float((s[0].double()-anchor).norm()),
                m=float((s[1].double()-base[1]).norm()),v=float((s[2].double()-base[2]).norm()))
