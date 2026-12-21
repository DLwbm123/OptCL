"""Reference norm of the constrained update along the original cumulative direction."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import (
    RowDual,LocalMetric,insensitive,leader,adjusted,descent,constrained,
)


def matched(z,mu,steps,tolerance):
    row,stats=constrained(z,mu,steps,tolerance)
    a,b=z.double(),row.double()
    length=a.norm().clamp_min(1.e-30)
    x=(a*(b.norm()/length)).to(z)
    out=torch.where(stats[1].bool(),x,z)
    selected=out.double()
    rms=length/math.sqrt(z.size(0))
    raw=selected.norm(dim=1).max()/rms
    now=selected.norm()/length
    turn=(selected-b).norm()/length
    diff=(selected.norm()-b.norm()).abs()/length
    direction=(selected-a*now).norm()/length
    record=torch.stack([stats[0],stats[1],raw,stats[3],now,turn,stats[6],
                        diff,direction,stats[7],stats[8]])
    return out,record.to(z)


class SameLength(RowDual):
    row_fields=("count","accepted","peak_control_sum","peak_row_sum","length","turn",
                "peak_bound","peak_match","peak_direction","peak_violation","peak_common")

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
        z,record = matched(z,cfg["curvature"],cfg["iterations_row"],cfg["row_tolerance"])
        info = s["row"]
        info[:6].add_(record[:6])
        info[6:].copy_(torch.maximum(info[6:],record[6:]))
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
