"""GPU-only preflight: dense and truncated merges, window target, graph vs eager."""
from pathlib import Path
import json
import sys
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_window_v363.optimizer import merge, build

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(497103)
def rand(*dims):
    return torch.randn(*dims, device="cuda", dtype=torch.float64)

errors = []
for n,k in [(10,10), (29,7)]:
    for _ in range(5):
        q,v = (torch.linalg.qr(rand(3,n,k)).Q for i in range(2))
        w, a = rand(3,5,n),rand(3,5,n)
        old,add = rand(3,k).abs(),rand(3,k).abs()
        x,y = (q*old[:,None])@q.mT,(v*add[:,None])@v.mT
        gram, cross = x+y, a@x+w@y
        val,vec = torch.linalg.eigh(gram)
        basis = vec[:,:,-k:]
        proj = basis@basis.mT
        u,t,e = merge(q,a@q,old,v,w@v,add)
        _,reset,_ = merge(q,w@q,old,v,w@v,add)
        errors += [float(((u*e[:,None])@u.mT-gram@proj).abs().max()),
                   float(((t*e[:,None])@u.mT-cross@proj).abs().max()),
                   float((reset-w@u).abs().max())]
assert max(errors)<1e-9

# Use fixed gradient addresses to exercise capture across three refreshes.
seed = rand(12,49).float()
grads = rand(83,12,49).float()
deltas = {}
for rule in ["none","carry01","carry1","info01","info1","reset1","fresh1"]:
    params=[torch.nn.Parameter(seed.clone()) for _ in (0,1)]
    opts=[build([p],rule) for p in params]
    for p in params:
        p.grad=torch.empty_like(p)
    for i,g in enumerate(grads):
        if i%20==0:
            entry=params[0].detach().clone()
        for j,(p,opt) in enumerate(zip(params,opts)):
            p.grad.copy_(g)
            opt.step(graph=bool(j))
        if rule=="reset1" and i%20==19:
            st=opts[0].state[params[0]]
            assert float((st["target"]-entry@st["q"]).abs().max()) < 2e-5
        if rule=="fresh1" and i==39:
            st=opts[0].state[params[0]]
            assert "sketch" not in st
            z=grads[[20,30]].double()
            z=z/torch.linalg.vector_norm(z,dim=(1,2),keepdim=True)
            empirical=(z.mT@z).mean(0)
            v=st["v"].double()
            assert float(((v*st["level"])@v.T-empirical).abs().max())<1e-6
    assert opts[1]._graph is not None
    delta=float((params[0].detach()-params[1].detach()).abs().max())
    assert delta<1.e-5 and opts[1].audit()["tick"]==83
    if rule!="none":
        assert opts[1].audit()["totals"]["correction_sq"]>0
    deltas[rule]=delta
print(json.dumps(dict(max_merge_error=max(errors),max_graph_difference=deltas,
                      local_gram=True,reset_entry=True,steps=83)))
