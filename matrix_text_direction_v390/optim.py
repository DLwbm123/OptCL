"""Use the frozen optimizer directly, changing only each newly sampled sketch."""
import json
import math
import os
from pathlib import Path
import torch
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_text_v388.optim import bytes_used, reference, consolidate


class FixedSigns(ResponseAdam):
    @torch.no_grad()
    def intervention(self):
        # Sum squared Frobenius norms over matrices. No n-by-n scatter matrix.
        sums = {}
        sizes = {}
        for ps in self.layout:
            p = ps[0]
            s = self.state[p]
            m, n = p.flatten(1).shape
            role = "B" if n == 4 else ("router" if m == 8 else "A")
            sizes[role] = sizes.get(role, 0) + len(ps)
            if role not in sums:
                sums[role] = p.new_zeros(2, dtype=torch.double)
            for i in range(0,len(ps),16):
                block = slice(i,i+16)
                factor = s["energy"][block].double().clamp_min(0).sqrt()[:,None]
                z = s["basis"][block].double() * factor
                dz = z * s["flip"][block]
                den = (z.mT @ z).square().sum()
                cross = (z.mT @ dz).square().sum()
                sums[role] += torch.stack((den,cross))
        result = {}
        for role, vector in sums.items():
            den, cross = vector.tolist()
            assert math.isfinite(den) and 0 <= cross <= den*(1+1.e-8)
            sq = max(0.,2.*(den-cross))
            result[role] = dict(count=sizes[role], reference_sq=den, difference_sq=sq,
                                relative=math.sqrt(sq/den) if den else None)
        return result

    @torch.no_grad()
    def step(self, closure=None):
        super().step(closure)
        group = self.param_groups[0]
        tick = group["tick"]
        if (tick-1)%10 == 0:
            # Sample steps never merge evidence or apply a correction.
            assert tick%5
            for j, ps in enumerate(self.layout):
                p = ps[0]
                state = self.state[p]
                m, n = p.flatten(1).shape
                width = min(8,m)
                if tick == 1:
                    rng = torch.Generator(device=p.device)
                    rng.manual_seed(209893+group["seed"]+j*193939)
                    bits = torch.randint(0,2,(len(ps),n,1),generator=rng,device=p.device)
                    state["flip"] = bits.float().mul_(2).sub_(1)
                assert state["rows"].shape[-1] == (1 if tick%20==1 else 2)*width
                state["rows"][:,:,-width:].mul_(state["flip"])
        if tick in (40,900):
            group.setdefault("interventions", {})[str(tick)] = self.intervention()
        if tick == 905:
            dst = Path("results")/f"direction-{int(os.environ['ROW'])}.json"
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(group["interventions"], indent=2, allow_nan=False)+"\n")
            os.replace(tmp,dst)


def continuous(params, rule, cfg):
    assert rule == "sign" and cfg["optimizer_seed"] == 0
    obj = FixedSigns(params, lr=cfg["lr"][rule], seed=cfg["optimizer_seed"])
    assert obj.param_groups[0]["gain"] == .05395185521001596
    return obj
