"""Per-block stability from two disjoint views. Operates on skew pullbacks."""
import torch


def reliability(left,right):
    x=left.flatten(1)
    y=right.flatten(1)
    denom=x.square().sum(1)+y.square().sum(1)
    together=2.*(x*y).sum(1)
    return torch.where(denom>0,together/denom.clamp_min(1.e-90),0.).clamp(0.,1.).sqrt()


def radius(raw,counts,mode,seed):
    if mode not in ("rms","shuffle"):
        return raw
    g=torch.Generator(device="cpu").manual_seed(seed)
    sections=[]
    for v in raw.split(counts):
        if mode=="rms":
            sections.append(v.square().mean().sqrt().expand_as(v))
        else:
            sections.append(v[torch.randperm(len(v),generator=g).to(v.device)])
    result=torch.cat(sections)
    assert torch.allclose(raw.square().sum(),result.square().sum(),atol=1.e-10)
    return result


def mix(terms,info):
    return sum(g*(info["weight"][k]/max(1.e-30,info["scale"][k])) for k,g in terms.items())


def solve(costs,halves,terms,counts,mode,seed,common):
    raw={key:costs[key] for key in terms}
    pilot,proof=common(raw)
    if mode=="plain":
        return pilot,proof,dict(rms=1.,zero=0.,min_gain=proof["lower"])
    left,right=(mix(view,proof) for view in halves)
    rho=reliability(left,right)
    bound=radius(rho,counts,mode,seed)
    r=bound[:,None,None]
    k,cert=common({name:g*r for name,g in raw.items()})
    k=k*r
    assert torch.all(k.flatten(1).norm(dim=1)<=bound+1.e-9)
    slopes=[float((k*g).sum())/max(proof["scale"][name],1.e-30) for name,g in raw.items()]
    assert min(slopes)>=-1.e-8
    return k,cert,dict(rms=float(rho.square().mean().sqrt()),zero=float((rho==0).double().mean()),
                       min_gain=min(slopes),pilot=proof["lower"])
