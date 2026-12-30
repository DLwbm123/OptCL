"""Use right-gradient support only to estimate the displacement prior at a boundary."""
import torch
from matrix_path_response_v359.optimizer import Response, modes, payload
from matrix_domain_allocation_v358.optimizer import AllocationMetric
from matrix_split_v230.optimizer import merge


def axes(x, k):
    """Top k triplets of a matrix, by ascending singular value within the slice."""
    y = x.T if x.size(0)>x.size(1) else x
    eigen, u = torch.linalg.eigh(y@y.T)
    e = eigen[-k:].clamp_min(0.)
    u = u[:, -k:]
    good = e > e.max()*1.e-12
    v = ((y.T@u)*good)/e.clamp_min(1.e-80).sqrt()
    return (v, e*good, u) if x.size(0)>x.size(1) else (u, e*good, v)


def supported(d,b,tail,rank,use_endpoint=False):
    """Return factors of the two marginal Grams of trunc_k(D sqrt(C)) / ||D||."""
    d, b = d.double(), b.double()
    k = min(rank,max(1,min(d.shape)//4))
    values, q = torch.linalg.eigh(b@b.T)
    values=values.clamp_min(0.)
    good=values>values.max()*1.e-12
    basis = (b.T@q)*(good/values.clamp_min(1.e-80).sqrt())
    gains = (values/(values+tail).clamp_min(1.e-80)).sqrt()
    # B is a sketch of the current domain only. No dense input square matrix.
    l, eig, small = axes((d@basis)*gains,k)
    r=basis@small
    u, raw, v = axes(d,k)
    total=d.square().sum().clamp_min(1.e-30)
    assert torch.all(eig<=raw+1.e-6*total)
    weights=eig/total
    scale=weights.sqrt()
    def alignment(a,z):
        w=(weights[:,None]*(a.T@z).square()*weights[None,:]).sum()
        return float(w/weights.square().sum().clamp_min(1.e-30))
    checks=dict(weights=weights.tolist(),raw_mass=float(raw.sum()/total),
                supported_mass=float(weights.sum()),left_alignment=alignment(l,u),
                right_alignment=alignment(r,v),tail_share=float(tail*d.size(1)/
                    (b.square().sum()+tail*d.size(1)).clamp_min(1.e-30)))
    assert checks["supported_mass"]<=1.00001
    if use_endpoint:
        l,r=u,v
    a,c=l*scale,r*scale
    assert torch.allclose(a.T@a,torch.diag(weights),atol=1.e-6,rtol=1.e-6)
    assert torch.allclose(c.T@c,torch.diag(weights),atol=1.e-6,rtol=1.e-6)
    return a,c,checks


class Supported(Response):
    def __init__(self,params,*,arm,**kwargs):
        assert arm in ("selected","weights","no_tail")
        self.variant=arm
        base="fixed" if arm=="no_tail" else "endpoint"
        super().__init__(params,arm=base,**kwargs)
        self.right=True

    @torch.no_grad()
    def _prepare(self,p):
        if "audit" in self.state[p]:
            return
        super()._prepare(p)
        s=self.state[p]
        if self.variant=="no_tail" and "past_fd" in s:
            b,tail,scale=s["past_fd"]
            # Preserve the mass and scale used at the next merge, remove only tail force.
            s["geometry"]=modes(b,torch.zeros_like(tail),scale)

    @torch.no_grad()
    def finish_task(self):
        if self.variant=="no_tail":
            return super().finish_task()
        cfg,=self.param_groups
        factors,details={},[]
        for p in cfg["params"]:
            if p.ndim<2:
                continue
            s=self.state[p]
            samples=s["sampled"]
            assert samples==(self.clock+self.every-1)//self.every
            # B and tau can both be left in sum units. Their common scale cancels.
            a,b,stats=supported(p.flatten(1)-s["entry"],s["batch"],s["noise"],cfg["rank"],
                                self.variant=="weights")
            k=a.size(1)
            factors[p]=(merge(s.get("left"),a,k),merge(s.get("right"),b,k),
                        s.get("cumulative",0.)+stats["supported_mass"])
            details.append(dict(rows=a.size(0),cols=b.size(0),samples=samples,**stats))
        # Use the established boundary audit and reset. Replace its candidate factors
        # before any optimizer update. Only the new marginal factors survive.
        result=AllocationMetric.finish_task(self)
        for p,(left,right,mass) in factors.items():
            self.state[p].update(left=left,right=right,cumulative=mass)
        result["history_bytes"]=sum(payload(self.state[p]) for p in cfg["params"])
        result["fd"]=details
        result["extra"]=dict(trial_max_norm=0.,trial_max_work=0.,projection_count=0,
                             path_sum=0.,base_work=0.,delta_sq=0.)
        self.clock=0
        return result
