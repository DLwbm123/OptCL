"""Match an explicit weighted calculation including the nonzero timing offset."""
from pathlib import Path
import json
import sys
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_shift_v367.observer import Change
assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(310144)
x=torch.randn(94,256,dtype=torch.double,device="cuda")
x[51:]+=1
errors=[]
for phase in [0,2,4]:
    obs=Change(phase)
    hist=[]
    for i,xx in enumerate(x,1):
        z=obs.consume(i,xx)
        if i<=phase or (i-phase)%5:
            assert z is None
            continue
        if i-phase>20:
            a=torch.tensor(hist,device=x.device,dtype=x.dtype)
            past=x[phase:i-5]
            mu=a@past
            var=(a@(past-mu).square().sum(1))/(1-a.square().sum())
            true=(x[i-5:i].mean(0)-mu).square().sum()/((.2+a.square().sum())*var)
            errors.append((true-z).abs())
        else:
            assert z is None
        hist=([.2]*5 if not hist else [w*.75 for w in hist]+[.05]*5)
err=torch.stack(errors).max().item()
assert err<1e-10
out=dict(error=err,estimates=len(errors))
print(out,flush=True)
(here/"results/math.json").write_text(json.dumps(out)+"\n")
