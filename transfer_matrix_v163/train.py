"""Paired development experiment. Independent T2 optimizers never receive old inputs."""
from collections import defaultdict
from pathlib import Path
import json
import copy
import sys
import time
import gc
import os
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from matrix import flat, norm, sq, tr, state, adjust, exact, Polynomial, root
import matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from response_optimizer.cifar import Images, Sequence, initialize, expand, score, now
from response_optimizer.upstream import load

cfg = json.loads(Path("lock.json").read_text())
poly = None
RATE = cfg["rate"]


def write(name, result):
    f = Path("results")/name
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    assert tmp.stat().st_size < cfg["bounds"]["records"]
    tmp.replace(f)


def weights(net):
    return [p for name,p in net.named_parameters() if p.ndim>=2 and not name.startswith("fc.")]


def train_mode(net):
    net.train()
    for mod in net.modules():
        if isinstance(mod,nn.modules.batchnorm._BatchNorm):
            mod.eval()


def ids2(seq):
    idx = seq.fit[1]
    labels = seq.lut[seq.train.y[idx]]
    omit = torch.stack([idx[labels==c][:30] for c in range(10,20)]).flatten()
    fit = idx[~torch.isin(idx,omit)]
    assert len(fit)==4200 and not torch.isin(fit,seq.valid[1]).any()
    return fit


def group_weights(net):
    by_shape = defaultdict(list)
    for p in weights(net):
        by_shape[tuple(flat(p).shape)].append(p)
    assert sum(map(len,by_shape.values()))==20
    return list(by_shape.values())


class Step:
    def __init__(self, net, stage, arm, seed, history=None, lengths=None):
        self.net = net
        self.parts = group_weights(net)
        self.stage, self.arm = stage,arm
        self.history = copy.deepcopy(history) if arm in ("turn","reverse","project") else None
        self.lengths = lengths
        self.rows = []
        self.vectors = [p for name,p in net.named_parameters() if p.ndim==1 and not name.startswith("fc.")]
        self.lr1 = -RATE*root(torch.ones((),device="cuda")*cfg["gamma"])
        self.sketch = []
        if stage==0:
            gen = torch.Generator(device="cuda").manual_seed(seed+878)
            for ps in self.parts:
                m = flat(ps[0]).size(0)
                omega = torch.randn(len(ps),m,cfg["rank"],generator=gen,device="cuda")
                self.sketch.append((omega,torch.zeros_like(omega)))

    def zero_grad(self):
        self.net.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        track = []
        col=0
        for i,ps in enumerate(self.parts):
            g = torch.stack([flat(p.grad) for p in ps])
            b,h,_ = poly(g,RATE)
            x = b
            if self.history is not None:
                x,stat=adjust(b,h,g,self.history[i],self.arm,cfg["nu"],cfg["eps_curv"])
                track.append(stat.squeeze(-2))
            elif self.arm=="equal":
                target = self.lengths[len(self.rows),col:col+len(ps),None,None]
                x = b*(target/norm(b).clamp_min(1e-26))
                track.append(norm(x).squeeze(-2))
                col+=len(ps)
            capture = self.stage==0 or self.history is not None
            if capture:
                before = torch.stack([flat(p) for p in ps])
            for p,z in zip(ps,x.unbind()):
                flat(p).add_(z)
            if capture:
                delta = torch.stack([flat(p) for p in ps])-before
                if self.stage==0:
                    omega,acc = self.sketch[i]
                    acc.add_((delta@(tr(delta)@omega))/sq(delta).clamp_min(1.e-23))
                else:
                    u,y,t,_,_=self.history[i]
                    t.add_(tr(y)@delta)
        if track:
            self.rows.append(torch.cat(track,dim=0))
        # Single-row vectors share the scalar root. Only the 10 new output rows move.
        for p in self.vectors:
            p.add_(p.grad*self.lr1)
        fc=self.net.fc
        fc.weight[-10:].add_(poly(fc.weight.grad[-10:],RATE)[0])
        fc.bias[-10:].add_(fc.bias.grad[-10:]*self.lr1)

    def diagnostics(self):
        if not self.rows:
            return {},None
        data=torch.stack(self.rows)
        assert torch.isfinite(data).all()
        if self.arm=="equal":
            err=(data.squeeze(-1)-self.lengths).abs().max()
            assert err<1.e-5
            return dict(length_residual=float(err)),None
        rate,prog,risk,planned,ref,slope,gain=data.unbind(-1)
        assert float(rate.max())<=cfg["nu"]+1.e-5
        assert float(prog.max())<1.e-4
        if self.arm=="turn":
            assert float(risk.max())<=1.e-8
        book=dict(count=rate.numel(),mean_ratio=float(rate.mean()),max_ratio=float(rate.max()),
                  active=float((rate>1.e-6).float().mean()),progress_error=float(prog.max()),
                  old_sum=float(risk.sum()),worse=float((risk>1.e-9).float().mean()),
                  max_risk=float(risk.max()),ref_descent=float(-slope.sum()),
                  first_ratio=float(rate[:25].mean()),last_ratio=float(rate[-25:].mean()),
                  rms_ratio=float(rate.square().mean().sqrt()))
        return book,planned.clone() if self.arm=="turn" else None


def evaluate(net,seq,k):
    _,z,y=seq.evaluate(net,k)
    v=score(z,y)
    for j,o in enumerate(v):
        sl=slice(j*500,(j+1)*500)
        o["loss"]=F.cross_entropy(z[sl],y[sl]).item()
    return v


def boundary(net, seq, opt, seed):
    start=now()
    net.eval()
    parts=opt.parts
    ps=sum(parts,[])
    rng=torch.Generator(device="cuda").manual_seed(seed+989)
    us=[]
    for _,acc in opt.sketch:
        q,r=torch.linalg.qr(acc)
        diag=r.diagonal(dim1=-2,dim2=-1).abs()
        assert (diag.min(-1).values>diag.max(-1).values*1e-7).all()
        us.append(q)
    us=sum([list(v.unbind()) for v in us],[])
    store=[flat(p).detach().clone() for p in ps]
    scales=[cfg["relative_delta"]*v.norm().clamp_min(.001)/math.sqrt(u.shape[1]) for v,u in zip(store,us)]
    obs=[[] for _ in ps]
    scores=[[] for _ in ps]
    batches=seq.train.batches(seq.fit[0],seed*10000+97)
    for _ in range(cfg["probe_batches"]):
        x,y=next(batches)
        vs=[torch.linalg.qr(torch.randn(v.size(1),u.size(1),device="cuda",generator=rng)).Q
            for u,v in zip(us,store)]
        delta=[(u@v.T)*scale for u,v,scale in zip(us,vs,scales)]
        def read(z):
            with torch.no_grad():
                for p,w,d in zip(ps,store,delta):
                    flat(p).copy_(w+z*d if z else w)
            return [flat(g) for g in torch.autograd.grad(F.cross_entropy(net(x),seq.lut[y]),ps)]
        g0=read(0)
        plus=read(1)
        minus=read(-1)
        for j,(u,v,d) in enumerate(zip(us,vs,scales)):
            obs[j].append(((plus[j]-minus[j])@v)/(2*d))
            scores[j].append(u.T@g0[j])
        del g0,plus,minus
    with torch.no_grad():
        for p,w in zip(ps,store):
            flat(p).copy_(w)
    memory=[]
    agreement=[]
    positive=[]
    index=0
    for group,U in zip(parts,opt.sketch):
        stop=index+len(group)
        u=torch.stack(us[index:stop])
        y=torch.stack([torch.stack(s) for s in obs[index:stop]])
        t=torch.stack([torch.stack(s).mean(0) for s in scores[index:stop]])
        first=y[:,::2].mean(1)
        second=y[:,1::2].mean(1)
        agreement.append(F.cosine_similarity(first.flatten(1),second.flatten(1)))
        mat=tr(u)@y.mean(1)
        positive.append((torch.linalg.eigvalsh((mat+tr(mat))*.5)>0).float().mean(-1))
        group_state=state(u,y.mean(1),t)
        assert all(torch.isfinite(a).all() for a in group_state)
        memory.append(group_state)
        index=stop
    assert index==20
    diag=dict(seconds=now()-start,probe_cosine=float(torch.cat(agreement).mean()),
              positive=float(torch.cat(positive).mean()),
              bytes=sum(t.numel()*t.element_size() for g in memory for t in g))
    return memory,diag

def run_phase(net,seq,phase,opt,seed,arm,inputs):
    events=[]
    snapshots=[]
    torch.cuda.reset_peak_memory_stats()
    start=now()
    train_mode(net)
    n=0
    losses=[]
    if phase:
        frozen=[p[:10].detach().clone() for p in net.fc.parameters()]
    for ep in range(cfg["epochs"]):
        for x,y in inputs.batches(seq.fit[0] if phase==0 else seq.fit[1], seed*10000+phase*100+ep):
            n+=1
            opt.zero_grad()
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                z=net(x)
                loss=F.cross_entropy(z[:,10*phase:],seq.lut[y]-10*phase)
            loss.backward()
            losses.append(loss.detach())
            nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
            if phase and arm=="turn" and n in cfg["check_steps"]:
                ps=weights(net)
                for j in (0,len(ps)//2,len(ps)-1):
                    snapshots.append((n,j,flat(ps[j].grad).clone()))
            e,f=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            e.record()
            opt.step()
            f.record()
            events.append((e,f))
        if ep in (0,4,9,14):
            print("stage",phase,arm,ep+1,n,round(now()-start,1),flush=True)
    total=now()-start
    peak=torch.cuda.max_memory_allocated()
    if phase:
        assert all(torch.equal(p[:10],q) for p,q in zip(net.fc.parameters(),frozen))
    assert n==cfg["steps"][phase] and torch.isfinite(torch.stack(losses)).all()
    times=[u.elapsed_time(v) for u,v in events]
    audit=[]
    for n0,j,g in snapshots:
        pred,h,bound=poly(g,RATE)
        oracle=exact(g,RATE)
        audit.append(dict(step=n0,index=j,relative=float(norm(pred-oracle)/norm(oracle).clamp_min(1e-25)),
                          angle_cos=float(F.cosine_similarity(pred.flatten(),oracle.flatten(),dim=0)),
                          bound=float(bound)))
    return dict(steps=n,seconds=total,peak_mib=peak/1048576,ms=float(np.median(times[10:])),
                mean_ms=float(np.mean(times[10:])),audit=audit,score=evaluate(net,seq,phase))


def run_one(order,seed,inputs,ref):
    seq=Sequence(inputs,order)
    seq.fit[1]=ids2(seq)
    assert seq.split=="development" and len(seq.fit[0])==4500
    print("pair",order,seed,flush=True)
    net=initialize(seed)
    expand(net,0,seed)
    opt=Step(net,0,"native",seed)
    first=run_phase(net,seq,0,opt,seed,"native",inputs)
    memory,info=boundary(net,seq,opt,seed)
    opt.zero_grad()
    del opt
    print("boundary",order,round(info["seconds"],2),info["bytes"],flush=True)
    expand(net,10,seed)
    initial=copy.deepcopy(net.state_dict())
    rows={}
    target=None
    for arm in cfg["arms"]:
        net.load_state_dict(initial)
        torch.manual_seed(seed+1)
        opt=Step(net,1,arm,seed,memory,target if arm=="equal" else None)
        rec=run_phase(net,seq,1,opt,seed,arm,inputs)
        rec["diagnostics"],lengths=opt.diagnostics()
        if arm=="turn":
            target=lengths
        rows[arm]=rec
        del opt
    del initial,net,memory
    gc.collect()
    others={}
    for arm in cfg["external"]:
        net=initialize(seed)
        records=[]
        for phase in (0,1):
            expand(net,10*phase,seed)
            if arm=="muon":
                opt=ref(net,phase,"muon",None)
            else:
                opt=torch.optim.Adam(net.parameters(),lr=2.5e-5)
            result=run_phase(net,seq,phase,opt,seed,arm,inputs)
            if arm=="muon":
                opt.end(cfg["steps"][phase])
            del opt
            records.append(result)
        others[arm]=records
        del net
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                first=first,boundary=info,arms=rows,external=others)


def main():
    global poly
    assert json.loads(Path("results/check.json").read_text())["gate"]=="pass"
    assert cfg["frozen"] and cfg["split"]=="development"
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print("device",torch.cuda.get_device_name(),torch.__version__,flush=True)
    poly=Polynomial("cuda",torch.float32,cfg["gamma"])
    ref=load(deterministic=True)
    inputs=Images("train")
    for order,seed in cfg["pairs"]:
        name=f"pair-{order}.json"
        if (Path("results")/name).exists():
            continue
        results=run_one(order,seed,inputs,ref)
        assert list(results["arms"])==cfg["arms"] and list(results["external"])==cfg["external"]
        write(name,results)
        print("complete",order,flush=True)
    print("done",flush=True)


if __name__=="__main__":
    main()
