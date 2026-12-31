"""One selected development stream. No stage notification to the optimizer."""
import json
import os
import sys
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.study import source
from matrix_probe_v364.optimizer import WindowStep, gram_error
from matrix_continuous_v361.analyze import score
from matrix_window_v363.timing import state_bytes

assert __debug__ and torch.cuda.device_count()==1
assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
os.chdir(source)
sys.path.insert(0,str(source))
from matrix_domain_transfer_v208.trial import model,Domains,cifar

seed=497103
seq=Domains("decision",3)
assert seq.names==["sketch","cartoon","photo","art_painting"]
net=model("transformer",seed)
opt=WindowStep(net.parameters())
matrices=[p for p in net.parameters() if p.ndim>=2]


class Train:
    def __init__(self):
        self.errors=[]
        self.audit=torch.zeros(5,device="cuda",dtype=torch.float64)

    def zero_grad(self):
        net.zero_grad(set_to_none=False)

    @torch.no_grad()
    def step(self):
        old=torch._foreach_mul(matrices,1.)
        opt.step()
        tick=opt.param_groups[0]["tick"]
        move=torch._foreach_sub(matrices,old)
        inner=torch.stack([x.sum() for x in torch._foreach_mul(move,[p.grad for p in matrices])])
        self.audit+=torch.stack([(inner>0).sum(),inner.clamp_min(0).sum(),-inner.sum(),
                       inner.square().sum(), (inner>0).sum()*int(tick>40 and tick%5==0)])
        if tick%20==0:
            err=gram_error(opt)
            assert err<1e-3,err
            self.errors.append(err)


wrapper=Train()
stages=[]
start=cifar.now()
for i in range(4):
    seq.enter(i)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(15):
        seq.epoch(net,wrapper,i,seed,ep)
    del seq.current
    tick=opt.param_groups[0]["tick"]
    assert tick==[300,480,615,780][i]
    assert torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all()
    assert torch.isfinite(wrapper.audit).all()
    ev=seq.evaluate(net,i)
    assert ev["total"]==[313,188,135,164][:i+1]
    stages.append(dict(tick=tick,**ev,peak=torch.cuda.max_memory_allocated(),
                       state=state_bytes(opt),audit=wrapper.audit.tolist()))
    print("stage",i,tick,ev["hits"],max(wrapper.errors),flush=True)
metrics=score([[100*h/n for h,n in zip(x["hits"],x["total"])] for x in stages])
result=dict(version=364,device=int(os.environ["DEVICE"]),model="transformer",order=3,seed=seed,
            rule="window",sequence=seq.names,split="decision",stages=stages,metrics=metrics,
            seconds=cifar.now()-start,matrix_count=len(matrices),gram=wrapper.errors,
            audit_fields=["positive_count","positive_sum","negative_net","squared_sum","positive_count_on_correction_steps"])
target=here/"results/run-0.json"
temp=target.with_suffix(".part")
temp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
temp.replace(target)
print("scores",metrics,flush=True)
