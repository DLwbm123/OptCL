"""Small CPU networks. Includes odd shapes, masking, state, gauge, and tight ties."""
from pathlib import Path
import json
import sys
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from response_control.actions import Control, panel_moments, matrix, array


class Factor(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.randn(3,13)*.2)
        self.b = nn.Parameter(torch.randn(9,3)*.06)

    def forward(self,x):
        return F.linear(F.linear(x,self.a),self.b)


def linear(layer):
    if isinstance(layer,Factor):
        return array(layer.b)@array(layer.a)
    return array(matrix(layer.weight))


def execute(mode,factor):
    torch.manual_seed(8173)
    layers = ([Factor(),Factor()] if factor else
              [nn.Conv2d(3,7,3),nn.Conv2d(14,2,1),nn.Linear(7,4)])
    lengths = torch.arange(1,17)%7+1 if factor else None
    optimizer = Control(layers,mode=mode)
    reports = []
    memory = []
    for task in range(5):
        inputs = ([torch.randn(16,7,13)+task*.15 for _ in layers] if factor else
                  [torch.randn(7,3,9,9),torch.randn(7,14,5,5),torch.randn(7,7)])
        def observe():
            return [layer(x) for layer,x in zip(layers,inputs)]
        if factor:
            before = panel_moments(layers,observe,lengths)
            for x in inputs:
                x[torch.arange(7)[None,:]>=lengths[:,None]] = 100.
            after = panel_moments(layers,observe,lengths)
            for a,b in zip(before,after):
                np.testing.assert_allclose(a.rows,b.rows,atol=1e-13)
                assert a.floor==b.floor
        current = optimizer.read(observe,lengths)
        optimizer.begin(observe,lengths)
        start = [linear(l) for l in layers]
        if task:
            assert optimizer.commit()==dict(unchanged=len(layers))
        for epoch in range(3):
            with torch.no_grad():
                for layer in layers:
                    for p in layer.parameters():
                        p.add_(torch.randn_like(p)*.012)
            proposal = [linear(l) for l in layers]
            report = optimizer.commit()
            actual = [linear(l) for l in layers]
            if not task:
                assert not report
                assert all(np.allclose(a,b,rtol=0.,atol=0.) for a,b in zip(actual,proposal))
                continue
            scores = [(h.energy(y-a)/h.energy(b-a),c.energy(y-b)/c.energy(b-a))
                      for h,c,a,b,y in zip(memory,current,start,proposal,actual)]
            np.testing.assert_allclose(np.mean(scores,axis=0),[report["old"],report["new"]],
                                       rtol=2e-8,atol=2e-8)
            assert report["gap"]<1e-6 and report["rounding"]<1e-4
            if mode=="isotropic" and not factor:
                for y,a,b in zip(actual,start,proposal):
                    np.testing.assert_allclose(y,(a+b)/2,atol=5e-8)
            reports.append(report)
        memory = [v.plus(w) for v,w in zip(memory,current)] if memory else current
        optimizer.finish(observe,lengths)
        assert not optimizer.maps and optimizer.retained==sum(m.nbytes for m in memory)
    return reports


if __name__=="__main__":
    torch.set_num_threads(1)
    all_runs = []
    for factors in (True,False):
        for rule in ("balanced","isotropic","equal","truncate"):
            if factors or rule!="truncate":
                all_runs.extend(execute(rule,factors))
    print(json.dumps(dict(writes=len(all_runs),gap=max(x["gap"] for x in all_runs),
                          rounding=max(x["rounding"] for x in all_runs)),indent=2))
