"""Compare the published angular rule to the actual imported callable on unit vectors."""
import json
import math
import os
from pathlib import Path
import sys
import torch


def compare(root):
    sys.path.insert(0,str(root))
    import ref
    dummy=torch.nn.Parameter(torch.zeros(4,4))
    opt=ref.FOGOForHF([dummy],lr=.0002,weight_decay=0.,min_fogo_dim=4)
    params=opt.param_groups[0]
    xi,eps=params["xi"],params["eps"]
    rows=[]
    for angle in (30,60,90,120,150):
        slow=torch.tensor([[1.,0.]])
        a=math.radians(angle)
        fast=torch.tensor([[math.cos(a),math.sin(a)]])
        v=ref._slerp_blend(slow,fast,xi=xi,eps=eps)
        got=math.degrees(math.atan2(float(v[0,1]),float(v[0,0])))
        variable=min(1.,max(0.,xi*(1+math.cos(a))))*angle
        assert abs(variable-got)<.001
        rows.append(dict(separation=angle,paper_nominal_deg=xi*angle,
                         code_nominal_deg=variable,code_actual_deg=got))
    quotas=opt.stage_freeze_quotas
    groups={depth:sum(quotas[f"lm.{depth}.{block}_proj"] for block in ("gate","up","down"))
            for depth in ("shallow","middle","deep")}
    return dict(xi=xi,eps=eps,angles=rows,per_depth=groups,
                total_lm=sum(groups.values()),extra_projector=quotas["mmproj"])


if __name__=="__main__":
    root=Path(os.getenv("ASSETS",Path(__file__).resolve().parent/"assets"))
    print(json.dumps(compare(root),indent=2))
