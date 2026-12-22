"""Check only the nontrivial reductions used by the cross-protocol table."""
from pathlib import Path
import sys
import json
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from matrix_split_v230.optimizer import SplitMetric,structure
from matrix_direction_v243.optimizer import DirectionControl
from matrix_dual_v244.optimizer import DualMetric
from matrix_competition_v257.optimizer import CompetitionMetric
from matrix_evidence.optimizer import ContinualMatrix

torch.set_num_threads(1)
torch.manual_seed(931542)


def fresh(m,n,*,strong=False):
    if strong:
        return torch.randn(m,1)@torch.randn(1,n)
    for _ in range(200):
        w=torch.randn(m,n)
        if structure(w)==0.:
            return w
    raise RuntimeError("no zero-score initialization")


def run(version,ctor,index,rows):
    path,=root.glob("*_v%d/plan.json"%version)
    options=json.loads(path.read_text())["parameters"][index]
    loaded=version in (255,257)
    growing=version==257
    a=[fresh(15,18,strong=loaded),fresh(26,7,strong=loaded),fresh(11,12),torch.randn(11)]
    b=[x.clone() for x in a]
    api=ContinualMatrix(a,lr=.1,condition=True,coefficient=.5,row_bound=rows)
    ref=ctor(b,lr=.1,**options)
    steps=0
    for stage in range(3):
        if stage and growing:
            a[2:]=[fresh(11,12),torch.randn(11)]
            b[2:]=[w.clone() for w in a[2:]]
            api=api.rebind(a)
            opt=ctor(b,lr=.1,**options)
            for w in b[:2]:
                opt.state[w]=ref.state[w]
            ref=opt
        for i in range(67):
            for j,(p,q) in enumerate(zip(a,b,strict=True)):
                g=torch.randn_like(p)
                if j>=2:
                    g-=g.mean(0)
                p.grad=g.clone()
                q.grad=g.clone()
            for op in (api,ref):
                op.param_groups[0]["lr"]=.05 if i<5 else .1
                op.step()
            for p,q in zip(a,b,strict=True):
                torch.testing.assert_close(p,q,rtol=0.,atol=0.)
            steps+=1
        cfg=api.param_groups[0]
        assert cfg["_activation"]==float(loaded)
        assert ("total" in api.state[a[2]])==(loaded and (stage==0 or growing))
        if loaded:
            assert (cfg["_pressure"]>0.)==bool(stage)
        api.finish_task()
        ref.finish_task()
        for p,q in zip(a[:3],b[:3],strict=True):
            for k in ("left","right"):
                torch.testing.assert_close(api.state[p][k],ref.state[q][k],atol=0.,rtol=0.)
    return steps


if __name__=="__main__":
    n=0
    for case,cls,row in [(230,SplitMetric,0),(243,DirectionControl,1),
                         (255,DualMetric,0),(257,CompetitionMetric,0)]:
        for flag in ([False,True] if case in (230,243) else [False]):
            n+=run(case,cls,row,flag)
    print(n,"steps with exact agreement on parameters and boundary factors")
