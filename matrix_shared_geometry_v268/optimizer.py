"""Transfer a compact right metric across separate, shape-compatible parameters."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_competition_v257.optimizer import LocalMetric,insensitive,leader,adjusted,descent


def accumulate(prior, a, mass, capacity):
    """Factor of the PSD sum, with cumulative upper bound on omitted directions."""
    if not 0. <= mass <= 1.00001 or not torch.isfinite(a).all():
        raise ArithmeticError("invalid group contribution")
    n = a.size(1)
    x = a.double().T
    x = x*(math.sqrt(mass)/x.norm().clamp_min(1.e-30))
    delta = 0.
    if prior is not None:
        b,delta = prior
        x = torch.cat([b.to(x),x],dim=1)
    k = min(capacity,*x.shape)
    if n <= x.size(1):
        val,u = torch.linalg.eigh(x@x.T)
        factor = u[:,-k:]*val[-k:].clamp_min(0.).sqrt()
    else:
        val,u = torch.linalg.eigh(x.T@x)
        factor = x@u[:,-k:]
    tail = float(val[-k-1].clamp_min(0.)) if len(val)>k else 0.
    if not math.isfinite(delta+tail) or not torch.isfinite(factor).all():
        raise ArithmeticError("nonfinite group factor")
    return factor.contiguous(),delta+tail


def prepare(prior,strength,tolerance,device):
    """Precompute a thin Woodbury solve once at the start of a stage."""
    b,delta = prior
    b = b.to(device=device,dtype=torch.float64)
    gamma = min(strength,tolerance/delta) if delta>0. else strength
    scalar = 1.+.5*gamma*delta
    rate = gamma/scalar
    eye = torch.eye(b.size(1),device=device,dtype=b.dtype)
    matrix = eye+rate*(b.T@b)
    bt = torch.linalg.solve(matrix,rate*b.T)
    return (b,bt,scalar,rate),gamma,gamma*delta


def rotate(z,b,bt,scalar,rate):
    """Return the equal-length reference. Reject a poor local solve."""
    a = z.double()
    length = a.norm()
    h = (a-(a@b)@bt)/scalar
    residual = (scalar*(h+rate*((h@b)@b.T))-a).norm()
    norm = h.norm()
    solve_error = 2.*residual/norm.clamp_min(1.e-30)
    trial = (h*(length/norm.clamp_min(1.e-30))).to(z)
    active = length>1.e-25
    valid = active & (norm>1.e-30) & (solve_error<1.e-6) & torch.isfinite(trial).all()
    y = torch.where(valid,trial,z)
    denom = length.clamp_min(1.e-25)
    distance = (y-z).norm()/denom
    gap = (y.norm().double()-length).abs()/denom
    initial = ((a@b)/denom).square().sum()
    final = ((y.double()@b)/denom).square().sum()
    return y,torch.stack([active,valid,distance,initial,final,gap,
                          torch.where(valid,solve_error,0.),(final-initial).clamp_min(0.)]).to(z)


class SharedMetric(AdaptiveMetric):
    """One group, fixed-width PSD factor per matrix shape. No per-task list."""
    rotation_fields = ("active","accepted","turn","before","after","max_gap",
                       "max_residual_bound","max_increase")

    def __init__(self,params,lr=.1,*,capacity=32,strength=16.,tolerance=.25,**kwargs):
        if not (type(capacity) is int and capacity>0 and 0.<=strength<math.inf and 0.<tolerance<1.):
            raise ValueError("invalid transport settings")
        super().__init__(params,lr,**kwargs)
        cfg, = self.param_groups
        cfg.update(capacity=capacity,strength=strength,tolerance=tolerance,bank={})

    @classmethod
    def factory(cls):
        # Captured state belongs to one optimizer stream, never to the trainer.
        bank = {}
        def make(params,**kwargs):
            instance = cls(params,**kwargs)
            instance.param_groups[0]["bank"] = bank
            return instance
        return make

    @torch.no_grad()
    def load_state_dict(self,state_dict):
        # PyTorch casts floating state tensors to parameter precision on reload.
        # Rebuild the double-precision system from the parameter group's factors.
        bank = self.param_groups[0]["bank"]
        super().load_state_dict(state_dict)
        cfg, = self.param_groups
        saved = dict(cfg["bank"])
        bank.clear()
        bank.update(saved)
        cfg["bank"] = bank
        for p in cfg["params"]:
            s = self.state[p]
            if "transport" in s:
                prior = bank[tuple(s["total"].shape)]
                values,gamma,bound = prepare(prior,cfg["strength"],cfg["tolerance"],p.device)
                s["transport"] = values
                s["adapt"] = (prior[1],gamma,bound)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        cfg, = self.param_groups
        if "total" not in s or not cfg["strength"]:
            return
        key = tuple(s["total"].shape)
        prior = cfg["bank"].get(key)
        if prior is not None:
            values,gamma,bound = prepare(prior,cfg["strength"],cfg["tolerance"],p.device)
            s["transport"] = values
            s["adapt"] = (prior[1],gamma,bound)
            s["rotation"] = p.new_zeros(len(self.rotation_fields))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,y,cost = LocalMetric._local(self,w,g,h,radius,s,cfg)
        if "total" not in s or cfg["weight"]==0.:
            return proposal,y,cost
        gamma = 1.-cfg["window"]
        s["combined"].lerp_(g.sum(0).square().sum(),gamma)
        s["mass"].lerp_(g.square().sum(),gamma)
        q = insensitive(s["combined"],s["mass"],cfg["threshold"])
        gate = cfg["weight"]*q*(2.*s["scale"]-1.).square()
        d = g-g.mean(0,keepdim=True)
        s["total"].add_(d)
        s["energy"].add_(d.square().sum())
        limit = cfg["size"]*math.sqrt(g.size(0))
        orig,n,b = leader(s["total"],s["energy"],limit,cfg["noise"])
        z,gain = orig,n.new_ones(())
        pressure = cfg["coefficient"]*s["exposure"]
        if pressure>0.:
            z,n,b,gain = adjusted(s["total"],s["energy"],limit,cfg["noise"],pressure)
        if "transport" in s:
            z,stats = rotate(z,*s["transport"])
            record = s["rotation"]
            record[:5].add_(stats[:5])
            record[5:].copy_(torch.maximum(record[5:],stats[5:]))
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        vals = s["response"]
        vals[:4].add_(torch.stack([gain,orig.norm(),z.norm(),(z-orig).norm()]))
        up = (g*actual).sum().clamp_min(0.)/(g.norm()*actual.norm()).clamp_min(1.e-30)
        vals[4:].copy_(torch.maximum(vals[4:],torch.stack([z.norm()/limit,up])))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        cfg, = self.param_groups
        bank = cfg["bank"]
        pending = dict(bank)
        additions,rotations = [],[]
        for p in cfg["params"]:
            s = self.state.get(p,{})
            if "rotation" in s:
                rotations.append([*s["adapt"],*s["rotation"].tolist()])
            if "total" not in s or not cfg["strength"]:
                continue
            mass = float(s["dual"][0])/max(1.,float(s["audit"][0]))
            if mass<=0. or not s["total"].count_nonzero():
                continue
            key = tuple(s["total"].shape)
            b,delta = pending[key] = accumulate(pending.get(key),s["total"],mass,cfg["capacity"])
            additions.append([*key,mass,b.size(1),delta,float(b.square().sum())])
        info = super().finish_task()
        bank.update(pending)
        extra = sum(b.nbytes for b,d in bank.values())
        info.update(shared=additions,rotation=rotations,
                    rotation_fields=["delta","strength","bound",*self.rotation_fields],
                    group_bytes=extra,group_shapes=len(bank))
        info["history_bytes"] += extra
        return info
