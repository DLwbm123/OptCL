"""Check the same-nonzero-gradient propagation law and sensitivity to horizon."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path("../transfer_transport_v144").resolve()))
from transport import response,flat

torch.manual_seed(512)
device="cuda" if torch.cuda.is_available() else "cpu"
for factory in (torch.optim.Adam,torch.optim.AdamW):
    p=torch.nn.Parameter(torch.randn(7,5,device=device,dtype=torch.float64))
    q=torch.nn.Parameter(p.detach().clone())
    opt=factory([p,q],lr=.001,weight_decay=0.)
    group=opt.param_groups[0]
    for t in range(1,31):
        g=torch.randn_like(p)*(1+(t%4))
        p.grad=g
        q.grad=g.clone()
        opt.step()
        if t==15:
            cut=t
            with torch.no_grad():
                q.add_(.001*torch.randn_like(q))
                opt.state[q]["exp_avg"].add_(torch.randn_like(q)*.03)
            e=opt.state[q]["exp_avg"]-opt.state[p]["exp_avg"]
            same=flat([q])-flat([p])
        if t>15:
            v=opt.state[p]["exp_avg_sq"]
            s=response(v,group,t,0)[0]
            same.add_((-group["betas"][0]**(t-cut)*s*e).flatten())
            assert torch.allclose(same,flat([q])-flat([p]),rtol=0.,atol=1.e-13)
            s,a=response(v,dict(group,eps=0.),t,5)
            assert float((a/s).std())<1e-12
            s2,a2=response(.04*v,dict(group,eps=0.),t,5)
            assert torch.allclose(a/s,a2/s2,rtol=0.,atol=1.e-12)
print("verified the matched-gradient recurrence and homogeneous response limit on",device)
