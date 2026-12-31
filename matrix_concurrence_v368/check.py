from pathlib import Path
import json
import sys
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_shift_v367.observer import Observer as Original
from matrix_concurrence_v368.observer import Observer

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(305885)
p=[torch.nn.Parameter(torch.randn(*shape,device="cuda")) for shape in [(7,64),(12,32),(12,32),(3,2,3,3),(12,)]]
q=[torch.nn.Parameter(x.detach().clone())for x in p]
a,b=Original(p),Observer(q)
for tick in range(1,91):
    for i,(x,y) in enumerate(zip(p,q)):
        x.grad=y.grad=torch.randn_like(x)*(3 if tick>43 and i==2 else 1)
    a.step()
    b.step()
assert all(torch.equal(x,y)for x,y in zip(p,q))
s,t=a.report(),b.report()
err=max(abs(min(row[1],row[4])-score) for ph in t for row,score in zip(s[ph],t[ph],strict=True))
assert err<1e-10
out=dict(error=err,steps=90,scores=sum(map(len,t.values())))
print(out,flush=True)
(here/"results/math.json").write_text(json.dumps(out)+"\n")
