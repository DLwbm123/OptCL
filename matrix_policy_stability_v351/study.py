"""Matched first-stage diagnostic. Each learner sees only the current total gradient."""
import gc
import sys
import time
import json
from pathlib import Path

here=Path(__file__).resolve().parent
previous=here.parent/"matrix_policy_transfer_v349"
sys.path.insert(1,str(previous))
import common
from common import save,resources,remaining
cfg=json.loads((here/"plan.json").read_text())
for k,v in cfg.items():
    if k in common.plan and k not in ("purpose","version","rules","frictions"):
        assert v==common.plan[k],k
assert cfg["frictions"]==common.plan["frictions"][:1]
common.root=here
common.setup()
import torch
import warp as wp
import simulation
simulation.root=previous
from simulation import Dynamics
from control import Pair,World,Trainer,evaluate,make_update,count_steps,B,U

n=cfg["batches"]
sections=("policy_matrix","policy_vector","value_matrix","value_vector")


class Update:
    def __init__(self,model,spec):
        self.model=model
        self.spec=spec
        self.all=list(model.parameters())
        self.fixed=[p for p in self.all if spec["matrices" if p.ndim>=2 else "vectors"]=="A"]
        self.ids={id(p) for p in self.fixed}
        self.rest=[p for p in self.all if id(p) not in self.ids]
        self.a=make_update(model,"full") if self.fixed else None
        self.b=torch.optim.Adam(self.rest,capturable=True,fused=True,**cfg["adam"]) if self.rest else None
        # The matrix initializer in A still sees all weights, even in the vector-only test.
        self.state={p:(self.a if id(p) in self.ids else self.b).state[p] for p in self.all}
        self.tick=torch.zeros(1,device="cuda",dtype=torch.long)
        self.log=torch.zeros(n*U,1+len(sections),device="cuda",dtype=torch.float64)
        values={id(p) for p in model.val.parameters()}
        # Read-only instrumentation, separate from the optimizer's inputs.
        self.groups=[[p for p in self.all if 2*(id(p) in values)+(p.ndim==1)==k]
                     for k in range(len(sections))]
        self.sizes=[sum(p.numel() for p in ps) for ps in self.groups]
        assert all(self.sizes) and sum(self.sizes)==191249

    def zero_grad(self,set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        if self.spec["clip"]:
            norm=torch.nn.utils.clip_grad_norm_(self.all,cfg["grad_cap"])
        else:
            norm=torch.stack([p.grad.norm() for p in self.all]).norm()
        old={p:p.clone() for p in self.all}
        if self.a is not None:
            grads=[p.grad for p in self.rest]
            for p in self.rest:
                p.grad=None
            self.a.step()
            for p,g in zip(self.rest,grads,strict=True):
                p.grad=g
        if self.b is not None:
            self.b.step()
        delta=[sum((p-old[p]).square().sum() for p in group) for group in self.groups]
        self.log.index_copy_(0,self.tick,torch.stack([norm,*delta]).double().view(1,-1))
        self.tick.add_(1)

    def diagnostic(self,idx):
        x=self.log[idx*U:(idx+1)*U]
        assert int(self.tick)==(idx+1)*U
        if not torch.isfinite(x).all():
            bad=[k for k,v in zip(("grad_norm",*sections),torch.isfinite(x).all(0).tolist(),strict=True) if not v]
            raise FloatingPointError("non-finite measurements: "+",".join(bad))
        assert count_steps(self)==(idx+1)*U
        mask=x[:,0]>cfg["grad_cap"]
        steps=int(mask.sum())
        first=int(mask.int().argmax())+idx*U+1 if steps else None
        return dict(max_grad=float(x[:,0].max()),over_limit=steps,first=first,
                    displaced=x[:,1:].sum(0).tolist())


@torch.no_grad()
def verify():
    base=Pair(772221)
    basic=Pair(772221)
    fixed=make_update(base,"full")
    adaptive=make_update(basic,"tuned")
    pairs=[]
    for rule in cfg["rules"]:
        net=Pair(772221)
        pairs.append((net,Update(net,rule)))
    rng=torch.Generator(device="cuda").manual_seed(43655)
    for t in range(4):
        for ps in zip(*(p.parameters() for p in [base,basic]+[m for m,_ in pairs]),strict=True):
            g=torch.randn(ps[0].shape,device="cuda",generator=rng)*.01
            for tensor in ps:
                tensor.grad=g.clone()
        fixed.step()
        adaptive.step()
        for net,op in pairs:
            op.step()
            for cur,a,b in zip(net.parameters(),base.parameters(),basic.parameters(),strict=True):
                assert torch.equal(cur,a if id(cur) in op.ids else b)
    print("checked hybrid writes on four shared gradients",flush=True)


def one(w,idx,policy):
    start=time.monotonic()
    seed=cfg["seed"]
    net=Pair(seed)
    op=Update(net,policy)
    w.reset(cfg["frictions"][0],77700+seed*100)
    tr=Trainer(w,net,op,77800+seed*100)
    blocks=[]
    mem=[]
    print("begin",idx,resources(),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for i in range(n):
        tr.update()
        try:
            row=tr.report(1)
            row.update(start=i,end=i+1,**op.diagnostic(i))
        except (AssertionError,FloatingPointError) as exc:
            reason=type(exc).__name__+" "+str(exc)
            save(f"results/stopped-{idx}.json",dict(slot=idx,blocks=blocks,resources=resources(),
                failed_batch=i+1,reason=reason,actual=int(op.tick),expected=(i+1)*U))
            raise
        blocks.append(row)
        if (i+1)%14==0 or i==0 or i+1==n:
            s=resources()
            mem.append(s["used_mib"])
            print("segment",idx,i+1,"KL",round(row["logs"][2],5),
                  "grad",round(row["max_grad"],3),"over",sum(x["over_limit"] for x in blocks),
                  "left",s["remaining"],flush=True)
            save("artifacts/progress.json",dict(slot=idx,blocks=blocks,resources=s))
            if remaining()<240:raise TimeoutError("time safeguard")
    assert all(torch.isfinite(x).all() for x in net.parameters())
    dt=time.monotonic()-start
    del tr
    result=evaluate(w,net,0)
    stats=resources()
    row=dict(slot=idx,name=policy["name"],batches=n,steps=n*B,updates=n*U,seed=seed,
             elements=dict(zip(sections,op.sizes,strict=True)),blocks=blocks,sampled_mib=max(mem+[stats["used_mib"]]),
             training_seconds=dt,pytorch_peak_bytes=torch.cuda.max_memory_allocated(),evaluation=result)
    print("done",idx,"independent",round(result["means"][0],3),stats,flush=True)
    save(f"results/run-{idx}.json",row)


def execute():
    assert remaining()>1200
    verify()
    w=World(Dynamics())
    for j,spec in enumerate(cfg["rules"]):
        if j==1 and (here/"results/interrupted.json").is_file():
            prior=json.loads((here/"results/interrupted.json").read_text())
            assert prior["slot"]==1 and len(prior["blocks"])==56 and spec["name"]=="guard"
            print("prior interrupted at slot",j,"kept separately",flush=True)
            continue
        dest=here/f"results/run-{j}.json"
        if dest.is_file():
            prev=json.loads(dest.read_text())
            assert prev["name"]==spec["name"] and prev["updates"]==n*U
            continue
        one(w,j,spec)
        gc.collect()
    print("complete",resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
