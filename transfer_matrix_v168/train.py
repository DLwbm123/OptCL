"""Ten-task experiments on the fixed development split; numeric, idempotent jobs."""
import os
import fcntl
from pathlib import Path
import sys
import gc
import json
import torch

root = Path(__file__).resolve().parent.parent
previous = root/"transfer_matrix_v167i"
sys.path.insert(0,str(previous))
from history import (base, cfg, configure, AllExits, MultiStep, transition, first_step,
                     flat, tr, sq, norm, basis)
from visions import ImageStep, initialize
from response_optimizer.cifar import epoch
from probe import Probe

out = Path("results")


class Measure(AllExits):
    def __init__(self,net,bank,seed,stage,scale):
        super().__init__(net,bank,seed,stage)
        self.factor = scale
        self.trace = [v.new_zeros((*v.shape[:-2],1,5),dtype=torch.float64) for v in self.v[:-1]]

    def constrain(self,i,g,x,weights,memory):
        proposal = super().constrain(i,g,x,weights,memory)
        return proposal if memory is None or self.factor==1 else proposal*self.factor

    def update(self,i,delta,memory):
        if memory is not None:
            v = self.v[i][...,:cfg["rank"]]*self.scale
            a = delta@v
            d = self.debt[i][...,:cfg["rank"]]*self.scale
            increase = (2*(d*a).sum((-1,-2),keepdim=True)+sq(a))
            self.trace[i].add_(torch.cat((norm(delta),sq(delta),sq(a),(increase>0).float(),increase),-1).double())
        super().update(i,delta,memory)

    def report(self,net,parts):
        names = {p:k for k,p in net.named_parameters()}
        ans = {}
        for i,ps in enumerate(parts):
            z = self.trace[i].squeeze(1)
            final = sq(self.debt[i][...,:cfg["rank"]]*self.scale).flatten()
            # Sum of signed increases telescopes across the stage; validate from T2.
            if self.tasks==1:
                assert torch.allclose(final.double(),z[:,4],atol=1e-6,rtol=1e-4)
            assert torch.isfinite(z).all() and (z[:,2]<=z[:,1]+1e-7).all()
            for p,row in zip(ps,z.tolist()):
                ans[names[p]] = row
        return ans


class Change(MultiStep):
    def __init__(self,net,seed,bank,rule,scale):
        super().__init__(net,seed,bank.left,rule)
        self.factor = scale

    def kernel(self):
        # Gradients are cleared before each new backward. Never scale new biases.
        if self.factor!=1:
            for p in self.vectors:
                p.grad.mul_(self.factor)
        return super().kernel()


@torch.no_grad()
def replace_new(bank,seed,stage):
    gen = torch.Generator(device="cuda").manual_seed(seed+510000+stage)
    for v in bank.right[:-1]:
        sub = v[...,-cfg["rank"]:]
        sub.copy_(basis(torch.randn(sub.shape,device=v.device,generator=gen)))


@torch.no_grad()
def evaluate(net,seq,stage):
    _,z,y = seq.evaluate(net,stage)
    assert z.shape==((stage+1)*500,(stage+1)*10) and torch.isfinite(z).all()
    pred = z.argmax(1)
    confusion = torch.bincount((y//10)*(stage+1)+pred//10,minlength=(stage+1)**2).reshape(stage+1,stage+1)
    local = z.reshape(-1,stage+1,10)[torch.arange(len(y),device=y.device),y//10].argmax(1)
    hits = [(p.view(stage+1,500).sum(1)).tolist() for p in [pred==y,local==y%10]]
    assert all(a<=b<=500 for a,b in zip(*hits))
    return dict(seen=hits[0],within=hits[1],groups=confusion.tolist())


def build(phase,arm,net,bank,seed,stage):
    if phase["id"]==0:
        m,a,_ = phase["arms"][str(arm)]
        return Change(net,seed,bank,Measure(net,bank,seed,stage,m),a)
    from design import create
    return create(phase,arm,net,bank,seed,stage)


def run_one(phase,job,images):
    model,pos,arm = job
    kind = cfg["models"][model]
    order,seed = phase["pairs"][pos]
    seq = base.Sequence(images,order)
    assert seq.split=="development" and seq.evalset is images
    assert not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
    assert seq.steps*cfg["epochs"]==540
    net = initialize(kind,seed,base)
    bank = probe = None
    stages = []
    start = base.now()
    for stage in range(10):
        k = 10*stage
        base.expand(net,k,seed)
        snapshot = [p[:k].detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        step_seed = seed+cfg["sketch_stride"]*max(0,stage-1)
        if not stage:
            opt = first_step(net,seed)
        else:
            opt = build(phase,arm,net,bank,step_seed,stage)
            initial = opt.signatures()
        before = base.now()
        for ep in range(cfg["epochs"]):
            epoch(net,opt,seq,stage,seed,ep)
        loop = base.now()-before
        assert all(torch.equal(p[:k],old) for p,old in zip(net.fc.parameters(),snapshot))
        extras = {}
        if stage:
            extras["verify"] = opt.verify(initial)
            del initial
            if hasattr(opt.rule,"report"):
                extras["trace"] = opt.rule.report(net,opt.parts)
        t = base.now()
        if stage<9:
            bank = transition(net,seq,stage,seed,opt,bank)
            if phase["id"]==0 and phase["arms"][str(arm)][2]:
                replace_new(bank,seed,stage)
            if phase["id"]!=0:
                from design import leave
                leave(phase,arm,net,bank,stage,opt,seed)
            assert bank.tasks==stage+1
        boundary = base.now()-t
        peak = torch.cuda.max_memory_allocated()
        del opt,snapshot
        net.zero_grad(set_to_none=True)
        scores = evaluate(net,seq,stage)
        if phase["audit"]:
            if not stage:
                probe = Probe(net,seq,bank,kind,seed,phase.get("sides",False))
            if stage+1 in phase["audit"]:
                audit = probe.inspect(net,seq,stage)
                assert audit["restore"]["raw"]==[scores[k][j] for j in [0,-1] for k in ["seen","within"]]
                assert audit["restore"]["all"][1]==stages[0]["within"][0]
                extras["probe"] = audit
        stages.append(dict(stage=stage+1,steps=cfg["steps"][0],frozen=k,loop=loop,boundary=boundary,
                           peak=peak,state=bank.nbytes,**scores,**extras))
        print("stage",*job,stage+1,round(loop,2),round(boundary,2),peak,flush=True)
    return dict(phase=phase["id"],job=job,model=kind,order=order,seed=seed,split=seq.split,
                device=int(os.environ["DEVICE"]),classes=seq.classes.tolist(),elapsed=base.now()-start,stages=stages)


def main():
    configure("development")
    code = int(os.environ["ROUND"])
    phase = json.loads(Path(f"phase{code}.json").read_text())
    assert phase["frozen"] and phase["id"]==code
    assert json.loads((out/f"check-{code}.json").read_text())["gate"]=="pass"
    slot = phase["slots"][os.environ["SLOT"]]
    assert slot["gpu"]==int(os.environ["DEVICE"]) in (5,6)
    images = base.Images("train")
    for job in slot["work"]:
        file = "run-"+"-".join(map(str,[code]+job))
        with Path(file+".lock").open("a+") as h:
            fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dest = out/(file+".json")
            if dest.is_file():
                old = json.loads(dest.read_text())
                assert old["job"]==job and len(old["stages"])==10
                continue
            assert len(list(out.glob("run-*.json")))<cfg["bounds"]["max_runs"]
            print("start",code,*job,flush=True)
            if job[-1]==99:
                from compare import reference
                record = reference(phase,job,images)
            else:
                record = run_one(phase,job,images)
            base.write(dest.name,record)
            del record
            gc.collect()
            torch.cuda.empty_cache()
            print("done",code,*job,flush=True)
    print("complete",flush=True)


if __name__=="__main__":
    main()
