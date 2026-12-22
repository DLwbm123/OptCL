"""Check the state effect of one train-mode boundary replay using only synthetic tensors.

Each call runs in a fresh CPU process with one pinned upstream source on sys.path.
Set OUTPUT_DIM to 10 or 100. Never calls an optimizer or reads data files.
"""
import os
from pathlib import Path
import random
import sys
import torch

torch.set_num_threads(1)
torch.manual_seed(117)
random.seed(117)
n=int(os.getenv("OUTPUT_DIM","10"))
task={10:"class_il_cifar10",100:"task_il_cifar100"}[n]
root=Path("visual_benchmark_v170/source")/task
assert (root/"train.py").is_file()
sys.path.insert(0,str(root.resolve()))
import models
from interventions.cl_methods.der_plus_plus import DERPlusPlus

model=getattr(models,"get_resnet18_CIFAR"+str(n))().cpu()
bank=DERPlusPlus(buffer_size=200 if n==10 else 500,replay_batch_size=32,
                 alpha=.1,beta=.5,temperature=2.)
probe=torch.randn(16,3,32,32)
bank.observe(torch.randn(32,3,32,32),torch.arange(32)%n,torch.randn(32,n))
buffers={k:b.clone() for k,b in model.named_buffers()}
params=[x.detach().clone() for x in model.parameters()]


@torch.no_grad()
def evaluate():
    return model.eval()(probe).clone()


before=evaluate()
assert torch.equal(before,evaluate())
model.train()
model.zero_grad()
bank.replay_loss(model,torch.device("cpu")).backward()
model.zero_grad()
after=evaluate()
assert all(torch.equal(x,y) for x,y in zip(params,model.parameters(),strict=True))
altered=[]
with torch.no_grad():
    for k,b in model.named_buffers():
        if not torch.equal(buffers[k],b):
            altered.append(k)
            if k.endswith("num_batches_tracked"):
                assert int(b-buffers[k])==1
            b.copy_(buffers[k])
assert torch.equal(before,evaluate()) and not torch.equal(before,after)
count=[sum(k.endswith(s) for k in altered)
       for s in ("running_mean","running_var","num_batches_tracked")]
assert sum(count)==len(altered) and min(count)>0
print(n,count,float((before-after).abs().max()),int((before.argmax(1)!=after.argmax(1)).sum()))
