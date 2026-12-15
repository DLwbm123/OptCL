"""Extend one historical action to the mean penalty over all previous exits."""
from pathlib import Path
from collections import defaultdict
import math
import sys
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"transfer_matrix_v167b"))
from plane import Plane, Step
from engine import base, cfg, study
from allocation import Inputs, Allocation
from matrix import tr, norm, dot, sq, flat, state, adjust


def matrix_groups(net):
    groups = defaultdict(list)
    for name,p in net.named_parameters():
        if p.ndim in (2,4) and not name.startswith("fc."):
            groups[tuple(flat(p).shape)].append(p)
    return list(groups.values())


def auxiliaries(net):
    assert all(p.ndim in (1,2,3,4) for p in net.parameters())
    return [p for name,p in net.named_parameters() if p.ndim==3 and not name.startswith("fc.")]


class RightInputs(Inputs):
    def finish(self):
        assert self.calls==cfg["steps"][0]*self.count
        rows = torch.cat(self.entries)
        assert torch.isfinite(rows).all()
        assert rows[:,0].max()<1e-4
        # Calls count equal-shape batches. Rows count the individual matrices.
        assert len(rows) in (21*cfg["steps"][0],50*cfg["steps"][0])
        return [basis(s) for _,s in self.parts],dict(count=len(rows))


def configure(split):
    base.group_weights = matrix_groups
    torch.backends.mha.set_fastpath_enabled(False)
    assert cfg["frozen"] and cfg["primary"]=="oblique" and cfg["reference"]=="fogo"
    assert cfg["history"]=="equal_weight_all_exits"
    cfg["steps"] = [cfg[split]["updates"]]*2  # same count at every stage
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    study.high = study.Higher("cuda",torch.float32)


def basis(sketch):
    q,r = torch.linalg.qr(sketch)
    d = r.diagonal(dim1=-2,dim2=-1).abs()
    assert (d.amin(-1)>1e-7*d.amax(-1)).all()
    return q


def first_step(net,seed):
    # Identical to the phase-one matrix proposals used in v167b.
    base.poly = RightInputs(study.high,len(base.group_weights(net))+1,seed,cfg)
    opt = base.Step(net,0,"native",seed)
    opt.vectors.extend(auxiliaries(net))
    return opt


def exit_statistics(net,seq,stage,seed,spaces):
    """Measure the outgoing task before leaving it. No old examples or test rows."""
    net.eval()
    parameters = sum(base.group_weights(net),[])
    us = [u for block in spaces for u in block.unbind()]
    assert len(parameters)==len(us) and len(us) in (20,49)
    accum = [[torch.zeros_like(u) for u in us] for _ in range(2)]
    batches = seq.train.batches(seq.fit[stage],seed*10000+stage*100+97)
    k = 10*stage
    count = 0
    for b in range(cfg["probe_batches"]):
        x,y = next(batches)
        for xx,yy in zip(x.split(cfg["microbatch"]),y.split(cfg["microbatch"])):
            logits = net(xx)[:,k:]
            assert logits.size(1)==10
            grad = torch.autograd.grad(F.cross_entropy(logits,seq.lut[yy]-k),parameters)
            for v,u,gg in zip(accum[b%2],us,grad):
                g = flat(gg)
                v.add_(g@(g.T@u))
            count += 1
    assert count==96
    groups = []
    offset = 0
    for u,ps in zip(spaces,base.group_weights(net)):
        stop = offset+len(ps)
        a,b = [torch.stack(side[offset:stop]) for side in accum]
        zero = u.new_zeros((len(ps),cfg["rank"],flat(ps[0]).size(1)))
        group = state(u,(a+b)/count,zero)
        assert all(torch.isfinite(x).all() for x in group)
        groups.append(group)
        offset = stop
    assert offset==len(us)
    return groups


def left_stack(history,new):
    if history is None:
        return [tuple(v.unsqueeze(0) for v in block) for block in new]
    assert len(history)==len(new)
    return [tuple(torch.cat((a,b.unsqueeze(0)),0) for a,b in zip(prev,group))
            for prev,group in zip(history,new)]


class History:
    """One left low-rank tuple per exit. Persistent right debts use unscaled columns."""
    def __init__(self,stage,left,right,debt):
        self.tasks = stage+1
        self.left,self.right,self.debt = left,right,debt
        assert len(left)==len(debt)==len(right)-1
        assert all(t[0].size(0)==self.tasks for t in left)
        assert all(v.size(-1)==self.tasks*cfg["rank"] for v in right+debt)
        tensors = [x for group in left for x in group]+right+debt
        self.nbytes = sum(z.numel()*z.element_size() for z in tensors)
        assert all(torch.isfinite(t).all() for t in tensors)


class AllExits(Plane):
    def __init__(self,net,bank,seed,stage):
        assert bank.tasks==stage
        # The current basis stays rank eight. Historical columns grow by eight per exit.
        one = [v[...,:cfg["rank"]] for v in bank.right]
        super().__init__("oblique",cfg,one,seed,net)
        self.base = Allocation("adaptive",cfg,bank.right)
        self.tasks = stage
        self.scale = math.sqrt(stage)
        self.v = [v/self.scale for v in bank.right]
        self.prior = bank.debt
        self.record = stage<cfg["tasks"]-1
        if self.record:
            gen = torch.Generator(device="cuda").manual_seed(seed+cfg["omega_seed"])
            self.right_probe = [torch.randn(v.shape,device=v.device,generator=gen) for v in one]
            self.right_sum = [torch.zeros_like(v) for v in one]
            gen.manual_seed(seed+878)
            self.left_probe = [torch.randn(*d.shape[:-1],cfg["rank"],device=d.device,generator=gen)
                               for d in self.prior]
            self.left_sum = [torch.zeros_like(u) for u in self.left_probe]

    def prepare(self,parts):
        super().prepare(parts)
        for dest,src in zip(self.debt[:-1],self.prior):
            assert dest.shape==src.shape
            dest.copy_(src/self.scale)
        del self.prior

    def __call__(self,i,g,b,h,weights,memory):
        s,h,active = self.base(i,g,b,h,weights,memory)
        if self.record:
            self.right_sum[i].add_((tr(s)@(s@self.right_probe[i]))/sq(s).clamp_min(1e-25))
        return s,h,active

    def update(self,i,delta,memory):
        super().update(i,delta,memory)
        if self.record and memory is not None:
            u = self.left_probe[i]
            self.left_sum[i].add_((delta@(tr(delta)@u))/sq(delta).clamp_min(1e-23))

    def summary(self):
        raw = torch.cat([s.reshape(-1,9) for s in self.stats])
        assert self.ready and torch.isfinite(raw).all()
        assert raw[:,6:8].amax()<1e-4
        assert (raw[:,0]/(cfg["steps"][1]-cfg["window"])).amax()<=cfg["cap"]+1e-5
        err = torch.cat([e.reshape(-1,2) for e in self.err])
        assert torch.isfinite(err).all() and err[:,0].amax()<1e-4
        return {label:dict(progress_error=raw[ids,6].amax().item(),
                           max_current_error=err[ids,0].amax().item())
                for label,ids in (("persistent",slice(None,-1)),("fresh",slice(-1,None)))}


def mean_turn(s,h,g,memory):
    """Separate local rotations, then average before one joint constrained solve."""
    k = memory[0].size(0)
    if k==1:
        return adjust(s,h,g,tuple(t[0] for t in memory),"turn",cfg["nu"],cfg["eps_curv"])
    batches = [v.unsqueeze(0).expand(k,*v.shape) for v in (s,h,g)]
    x,stats = adjust(*batches,memory,"turn",cfg["nu"],cfg["eps_curv"])
    # Diagnostic quantities are worst individual proposals, not a bound on their mean.
    return x.mean(0),stats.amax(0)


class MultiStep(Step):
    def __init__(self,net,seed,memory,rule):
        super().__init__(net,seed,memory,rule)
        self.vectors.extend(auxiliaries(net))

    def telemetry(self):
        data = torch.stack(self.rows)
        assert data.shape==(cfg["steps"][1],1+sum(map(len,self.parts)),12)
        assert torch.isfinite(data).all()
        assert data[:,:,0].amax()<=cfg["nu"]+1e-5
        assert data[:,:,1].amax()<1e-4 and data[:,:,2].amax()<=1e-8
        return {label:dict(max_error=data[:,ids,10].amax().item(),count=data[:,ids,10].numel())
                for label,ids in (("persistent",slice(None,-1)),("fresh",slice(-1,None)))}

    def block(self,i,g,weights,memory):
        if memory is None:
            return super().block(i,g,weights,memory)
        b,h,_ = study.high(g,base.RATE)
        s,h,active = self.rule(i,g,b,h,weights,memory)
        x,stats = mean_turn(s,h,g,memory)
        gb = dot(g,b)
        bn = norm(b).clamp_min(1e-25)
        metrics = torch.cat([stats,active.float(),norm(s)/bn,norm(s-b)/bn,
                             dot(g,x-b).abs()/gb.abs().clamp_min(1e-19),
                             dot(g,x)/gb.clamp_max(-1e-19)],dim=-1)
        return self.rule.constrain(i,g,x,weights,memory),metrics.reshape(-1,12)

    @torch.no_grad()
    def signatures(self):
        # Both expressions should remain constant through all actual matrix writes.
        values = []
        for i,ps in enumerate(self.parts):
            w = torch.stack([flat(p) for p in ps])
            _,y,t,_,_ = self.history[i]
            values.extend((t-tr(y)@w,self.rule.debt[i]-w@self.rule.v[i]))
        values.append(self.rule.debt[-1]-self.net.fc.weight[-10:]@self.rule.v[-1])
        return values

    def verify(self,initial):
        action = self.rule.summary()
        stats = self.telemetry()
        assert stats["persistent"]["count"]==sum(map(len,self.parts))*cfg["steps"][1]
        assert stats["fresh"]["count"]==cfg["steps"][1]
        delta = max((a-b).abs().max().item() for a,b in zip(initial,self.signatures()))
        assert delta<1e-4
        return dict(history_count=self.rule.tasks,signature_error=delta,
                    slope_error=max(s["progress_error"] for s in (action["persistent"],action["fresh"])),
                    current_error=max(s["max_current_error"] for s in (action["persistent"],action["fresh"])),
                    previous_turn_error=max(s["max_error"] for s in stats.values()),
                    active_rank=self.rule.c[0].size(-1),prior_rank=self.rule.v[0].size(-1))


def transition(net,seq,stage,seed,opt,bank):
    """Append the new memory without touching past data or retaining a full checkpoint."""
    net.zero_grad(set_to_none=True)
    if stage==0:
        assert bank is None
        vs,info = base.poly.finish()
        assert info["count"]==(1+sum(map(len,opt.parts)))*cfg["steps"][0]
        us = [basis(acc) for omega,acc in opt.sketch]
        base.poly = study.high
        previous = None
        debts = [u.new_zeros((*u.shape[:-2],u.size(-2),cfg["rank"])) for u in us]
    else:
        assert bank.tasks==stage
        us = [basis(t) for t in opt.rule.left_sum]
        fresh = [basis(t) for t in opt.rule.right_sum]
        vs = [torch.cat((a,b),-1) for a,b in zip(bank.right,fresh)]
        previous = opt.history
        debts = [torch.cat((d*opt.rule.scale,torch.zeros_like(u)),-1)
                 for d,u in zip(opt.rule.debt[:-1],us)]
    left = exit_statistics(net,seq,stage,seed,us)
    return History(stage,left_stack(previous,left),vs,debts)
