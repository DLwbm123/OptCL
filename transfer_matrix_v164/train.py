"""Ablate boundary measurement and polynomial accuracy on three fresh orders."""
from pathlib import Path
import sys
import gc
import copy
import torch
from torch.nn import functional as F
import json

here=Path.cwd()
prev=here.parent/"transfer_matrix_v163"
sys.path.insert(0,str(prev))
import train as base
from matrix import flat,norm,state,Polynomial,exact,tr
from speed import Replay
from curve import Higher

cfg=base.cfg


def moments(net,seq,memory,seed):
    start=base.now()
    net.eval()
    ps=sum(base.group_weights(net),[])
    us=sum([list(v[0].unbind()) for v in memory],[])
    accum=[[torch.zeros_like(u) for u in us] for _ in range(2)]
    batches=seq.train.batches(seq.fit[0],seed*10000+97)
    count=0
    for b in range(cfg["probe_batches"]):
        x,y=next(batches)
        for xx,yy in zip(x.split(cfg["microbatch"]),y.split(cfg["microbatch"])):
            grad=torch.autograd.grad(F.cross_entropy(net(xx),seq.lut[yy]),ps)
            for v,u,gg in zip(accum[b%2],us,grad):
                g=flat(gg)
                v.add_(g@(g.T@u))
            count+=1
    assert count==96
    cov,sphere,reset=[],[],[]
    cos=[]
    j=0
    for u,y,t,h,_ in memory:
        k=j+u.size(0)
        left,right=[torch.stack(d[j:k]) for d in accum]
        cos.append(F.cosine_similarity(left.flatten(1),right.flatten(1),eps=1.e-24))
        cov.append(state(u,(left+right)/count,torch.zeros_like(t)))
        sphere.append(state(u,u,torch.zeros_like(t)))
        reset.append((u,y,torch.zeros_like(t),h,_))
        j=k
    assert j==20
    return (dict(original=memory,reset=reset,turn=cov,radius=sphere,joint=cov),
            dict(count=count,seconds=base.now()-start,cosine=torch.cat(cos).mean().item()))


class Profile(Replay):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.samples=[]
        self.count=0

    def step(self):
        self.count+=1
        if self.history is not None and self.count in cfg["check_steps"]:
            ps=base.weights(self.net)
            for k in (0,10,19):
                self.samples.append((self.count,k,flat(ps[k].grad).clone()))
        super().step()

    def audit(self):
        result=[]
        for step,i,g in self.samples:
            ref=exact(g,base.RATE)
            entry=dict(step=step,index=i)
            for name,p in [("seven",low),("fifteen",high)]:
                b,_,_=p(g,base.RATE)
                entry[name]=(norm(b-ref)/norm(ref).clamp_min(1e-22)).item()
            result.append(entry)
        return result


def run(order,seed,inputs):
    seq=base.Sequence(inputs,order)
    seq.fit[1]=base.ids2(seq)
    print("pair",order,seed,flush=True)
    net=base.initialize(seed)
    base.expand(net,0,seed)
    base.poly=low
    opt=base.Step(net,0,"native",seed)
    first=base.run_phase(net,seq,0,opt,seed,"native",inputs)
    memory,info=base.boundary(net,seq,opt,seed)
    opt.zero_grad()
    del opt
    sources,mstat=moments(net,seq,memory,seed)
    base.expand(net,10,seed)
    start=copy.deepcopy(net.state_dict())
    results={}
    for name in cfg["arms"]:
        base.poly=high if name in ["fine","joint"] else low
        net.load_state_dict(start)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(seed+1)
        if name in sources:
            opt=Profile(net,1,"turn",seed,sources[name],graph=True)
        else:
            # Plain steps have no per-step diagnostics. Supply a scalar slot for graph capture.
            opt=Plain(net,1,"plain",seed,graph=True)
        result=base.run_phase(net,seq,1,opt,seed,"branch_"+name,inputs)
        if name in sources:
            result["diagnostics"],_=opt.diagnostics()
            result["audit"]=opt.audit()
        results[name]=result
        del opt
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),first=first,
                boundary=info,moment=mstat,arms=results)


class Plain(Replay):
    def step(self):
        if len(self.rows)<5:
            base.Step.step(self)
            self.rows.append(None)
            return
        if self.g is None:
            self.addresses=[p.grad.data_ptr() for p in self.net.parameters()]
            self.g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                base.Step.step(self)
        assert self.addresses==[p.grad.data_ptr() for p in self.net.parameters()]
        self.g.replay()


if __name__=="__main__":
    assert json.loads(Path("results/check.json").read_text())["gate"]=="pass"
    assert cfg["split"]=="development" and cfg["frozen"]
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    low=Polynomial("cuda",torch.float32)
    high=Higher("cuda",torch.float32)
    inputs=base.Images("train")
    for pair in cfg["pairs"]:
        name=f"pair-{pair[0]}.json"
        if not (Path("results")/name).exists():
            base.write(name,run(*pair,inputs))
            gc.collect()
            print("complete",pair[0],flush=True)
    print("done",flush=True)
