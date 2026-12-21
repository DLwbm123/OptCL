"""Recover the three reference maps exactly, and restart with model gradients."""
from copy import deepcopy
from pathlib import Path
import json
import torch
from torch import nn
from optimizer import JointMetric,WorkMetric,AnchorMetric
from matrix_split_v230.optimizer import SplitMetric

torch.manual_seed(53)
torch.set_num_threads(1)
def params(n):
    root = Path(__file__).resolve().parents[1]
    return json.loads(next(root.glob(f"*_v{n}/plan.json")).read_text())["parameters"][0]

for base,cls,kw in [(230,SplitMetric,{}),(240,AnchorMetric,{"limit":1.}),(246,WorkMetric,{"pull":0.})]:
    net = nn.Sequential(nn.Linear(40,48),nn.Tanh(),nn.Linear(48,10))
    if base!=230:
        with torch.no_grad():
            net[0].weight.copy_(torch.randn(48,3)@torch.randn(3,40))
    twin = deepcopy(net)
    op = JointMetric(net.parameters(),**dict(params(247),**kw))
    ref = cls(twin.parameters(),**params(base))
    for t in range(1 if base==240 else 3):
        for _ in range(12):
            x,y = torch.randn(16,40),torch.randint(10,(16,))
            for o,m in ((op,net),(ref,twin)):
                o.zero_grad()
                nn.functional.cross_entropy(m(x),y).backward()
                o.step()
            assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
        s = op.finish_task()
        ref.finish_task()
        assert len(s.get("anchor",[]))==int(base==240)
    print("Exact CPU comparison",base)

for net,shape in [(nn.Sequential(nn.Conv2d(3,8,3),nn.SiLU(),nn.Conv2d(8,4,1)),(5,3,10,10)),
                  (nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True),(4,8,16)),
                  (nn.Sequential(nn.Linear(24,48),nn.Tanh(),nn.Linear(48,3)),(8,24))]:
    original = next(p for p in net.parameters() if p.ndim>=2)
    with torch.no_grad():
        original.copy_(original[:1].expand_as(original).clone())
    op = JointMetric(net.parameters(),span=3)
    for t in range(3):
        for i in range(10):
            op.zero_grad()
            net(torch.randn(*shape)).square().mean().backward()
            op.step()
        twin = deepcopy(net)
        copy = JointMetric(twin.parameters(),span=3)
        copy.load_state_dict(deepcopy(op.state_dict()))
        x = torch.randn(*shape)
        for model,o in ((net,op),(twin,copy)):
            o.zero_grad()
            model(x).square().mean().backward()
            o.step()
        assert all(torch.equal(p,q) for p,q in zip(net.parameters(),twin.parameters(),strict=True))
        stats = op.finish_task()
        assert t==0 or "anchor" not in stats
        assert all(set(s)<={"previous","score","left","right"} for s in op.state.values())
        a = stats["allocation"]
        assert abs(a["assigned_structured"]+a["work_free"]-stats["totals"]["work"])<1.e-4
print("All three modules passed task boundaries, restart and state constraints.")
