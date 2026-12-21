"""Static, supported parameter set: the two implementations must agree."""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import runpy, torch, copy
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_dual_v244.optimizer import DualMetric
study=runpy.run_path(str(here/"study.py"))
p=study["validate"](study["here"])
torch.manual_seed(61019)
a=torch.nn.Sequential(torch.nn.Linear(12,24),torch.nn.GELU(),torch.nn.Linear(24,15),torch.nn.GELU(),torch.nn.Linear(15,7))
with torch.no_grad():
 for i in [0,2]:
  m,n=a[i].weight.shape
  a[i].weight.copy_(torch.randn(m,2)@torch.randn(2,n)*.04)
b=copy.deepcopy(a)
state=p["parameters"][0]
o=AdaptiveMetric(a.parameters(),**state)
q=DualMetric(b.parameters(),**{k:v for k,v in state.items() if k not in ("condition","coefficient")})
for j in range(4):
 for _ in range(37):
  x,y=torch.randn(8,12),torch.randint(7,(8,))
  for m,op in ((a,o),(b,q)):
   op.zero_grad(); torch.nn.functional.cross_entropy(m(x),y).backward(); op.step()
  assert all(torch.equal(u,v) for u,v in zip(a.parameters(),b.parameters(),strict=True))
 c=o.finish_task();q.finish_task()
 print(j,c["context"],len(c["response"]),c["response"][0][:2] if j==0 else "")
 assert c["context"]==[1.] and len(c["response"])==int(j==0)
print("parameter trajectories coincide:",148,"runs planned:",len(p["jobs"]))
