import sys
from pathlib import Path
import torch
import json
sys.path.insert(0,str(Path.cwd().parent/"transfer_matrix_v163"))
from matrix import root, tr, norm
from curve import Higher

torch.manual_seed(422100)
torch.backends.cuda.matmul.allow_tf32=False
poly=Higher("cuda",torch.float64)
errors=[]
for m,n in ((32,65),(64,147),(128,256)):
    g=torch.randn(8,m,n,device="cuda",dtype=torch.float64)
    g[0]=0
    g[1]=torch.eye(m,n,device="cuda",dtype=g.dtype)
    g[2]=g[2,:1].expand_as(g[2]).clone()
    actual,h,L=poly(g,.1)
    left,s,right=torch.linalg.svd(g,full_matrices=False)
    x=s.square()*m/s.square().sum(-1,keepdim=True).clamp_min(1e-27)
    theta=torch.acos((1-2*x/L.squeeze(-1)).clamp(-1,1))
    w=root(L*poly.nodes)@poly.map
    val=(w*torch.cos(theta[...,None]*torch.arange(16,device="cuda"))).sum(-1)
    target=(left*(-.1*val*s).unsqueeze(-2))@right
    err=(norm(actual-target)/norm(target).clamp_min(1e-18)).max().item()
    assert err<1e-8
    errors.append(err)
Path("results/check.json").write_text(json.dumps(dict(gate="pass",errors=errors)))
print("passed",errors,flush=True)
