"""CUDA graph smoke check on synthetic matrices, without training or images."""
import json
import os
from pathlib import Path
import torch
from update import Operator

conf=json.loads(Path("plan.json").read_text())
assert conf["frozen"] and int(os.environ["DEVICE"])==conf["device"]
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(139831)
model=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(*shape,device="cuda")*.01)
                              for shape in [(32,3,3,3),(64,64,3,3),(64,64,3,3),(512,64),(10,512),(10,)]])
params=list(model.parameters())
for p in params:
    p.grad=torch.empty_like(p)
bank=None
summary=[]
for stage in range(3):
    op=Operator(model,stage,123,"signed",bank,conf,True)
    for j in range(10):
        for p in params:
            p.grad.normal_(std=.0001)
        op.step()
    torch.cuda.synchronize()
    bank,checks=op.finish()
    assert checks["steps"]==10 and checks["stored"]==5
    assert checks["mean"]["multiplier"]>=1 and checks["peak"]["write_error"]<1e-4
    if stage:
        assert 0<checks["mean"]["coverage"]<1
    summary.append(dict(stage=stage+1,bytes=bank.nbytes,**checks["peak"]))
    print("phase",stage+1,bank.nbytes,flush=True)
assert len({z["bytes"] for z in summary})==1
Path("probe.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
