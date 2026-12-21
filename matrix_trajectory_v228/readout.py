"""Evaluation only. Never expose held-out observations to the optimizer.

Loaded only by the separately planned paired study. Runs in the outer
trainer, with the optimizer and its statistics treated as read-only.
"""
from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F

from .history import observe
from .solver import A0, Problem, dot


@contextmanager
def evaluation(model):
    flags = [(layer, layer.training) for layer in model.modules()]
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        try:
            model.eval()
            yield
        finally:
            for layer, flag in flags:
                layer.training = flag


def balanced(dataset, phase, device):
    """Same 100 examples per group, from v220/221 training-file holdouts."""
    subset = dataset._task_test_datasets[phase]
    data = subset.dataset
    labels = torch.as_tensor(data.targets, dtype=torch.long)
    ids = torch.as_tensor(subset.indices, dtype=torch.long).sort().values
    classes = tuple(sorted(map(int, dataset._task_schedule[phase])))
    assert len(classes) in (2, 10) and len(ids)==(1000 if len(classes)==2 else 500)
    selected = torch.cat([ids[labels[ids]==c][:100//len(classes)] for c in classes])
    images = data.fixed if len(classes)==2 else data.saved
    assert len(selected)==100 and len(set(selected.tolist()))==100
    return images[selected].to(device), labels[selected].to(device), classes


def read(logits, labels, classes, base=None):
    col = torch.as_tensor(classes,device=logits.device)
    within = col[logits[:,col].argmax(1)]
    other = torch.ones(logits.size(1),device=logits.device,dtype=torch.bool)
    other[col] = False
    margin = logits[:,col].amax(1) - logits[:,other].amax(1)
    loss = F.cross_entropy(logits.double(), labels)
    values = [loss, (logits.argmax(1)==labels).double().mean(),
              (within==labels).double().mean(), margin.double().mean()]
    if base is not None:
        values.append(F.kl_div(logits.double().log_softmax(1),
                               base.double().softmax(1),reduction="batchmean"))
    return torch.stack(values)


def driver(group, indices=None):
    params = group.params if indices is None else [group.params[i] for i in indices]
    x = -group.batch(p.grad if p.grad is not None else torch.zeros_like(p) for p in params).double()
    length = torch.linalg.vector_norm(x, dim=(1,2), keepdim=True)
    return x / torch.where(length>0,length,1.)


def measured_solutions(opt, rate):
    """Identical pre-write inputs. No temporary step is ever committed."""
    rows = []
    for group in opt.groups:
        g = driver(group)
        size = .0004 * math.sqrt(g[0].numel()) * (rate/opt.base) / A0
        prob = Problem(g, group.bank, size, 0.)
        def evaluate(x):
            f, e, ok, *_ = prob.evaluate(x)
            at = group.bank.obs(x)
            feasible = ((at>=prob.lo-1e-10)&(at<=prob.hi+1e-10)).all(1)
            work = dot(g,x)
            ok &= feasible & (work >= -1e-10) & (dot(x,x)<=1+1e-10)
            return torch.stack([ok.double(), f, e, work],1).tolist()

        vals = {}
        for name, fn in (("L", prob.legacy_step), ("Once", lambda: prob.solve(once=True)),
                         ("S", prob.solve),
                         ("tight", lambda: prob.solve(absolute=1e-10,rel=1e-7,limit=500))):
            try:
                solution, _ = fn()
                vals[name] = evaluate(solution)
            except ArithmeticError:
                # Retain missing coverage explicitly. The production solve
                # has its own fatal checks and is never replaced here.
                vals[name] = [None]*len(g)
        for j,p in enumerate((.95*prob.reference).tolist()):
            entry = dict(block=group.offset+j, floor=p)
            for name,all_rows in vals.items():
                v = all_rows[j]
                entry[name] = v[1:] if v and v[0] and all(map(math.isfinite,v)) else None
            rows.append(entry)
    return rows


def selected(model, opt):
    params = list(model.named_parameters())
    conv = [p for _,p in params if p.ndim==4 and min(p.shape[-2:])>1]
    # Use registration order, including both ends of the non-pointwise stack.
    # In the usual ResNet-18 this gives indices 0, 4, 8, 12, 16.
    chosen = [conv[round(i*(len(conv)-1)/4)] for i in range(5)]
    chosen.append([p for _,p in params if p.ndim==2][-1])
    loc = {id(p):(group,j) for group in opt.groups for j,p in enumerate(group.params)}
    names = {id(p):name for name,p in params}
    return [(names[id(p)], *loc[id(p)]) for p in chosen]


def factors(obs, j, tail):
    h = obs["h"][j]
    u, v = obs["u"][j], obs["v"][j]
    score = float(h @ obs["C"][j,2] @ h)/tail
    if float(obs["bounds"][j,0]) <= 0:
        return None, score
    # The core SVD suffices. Zero-padded columns have zero energy.
    l,s,r = torch.linalg.svd(h.reshape(u.size(1),v.size(1)),full_matrices=False)
    return (u @ l, s, v @ r.T), score


def responses(model, sample, base, name, group, index, h1, h0, seed):
    """Functional perturbations of one parameter. Only scalar readouts survive."""
    images, labels, classes = sample
    param = group.params[index]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    u,s,v = h1

    def random_side(x):
        z = torch.randn(x.shape, generator=generator, dtype=torch.double)
        return torch.linalg.qr(z,mode="reduced").Q.to(x.device)

    def directions():
        yield "candidate", h1
        if h0 is not None:
            yield "first", h0
        yield "left", (random_side(u),s,v)
        yield "right", (u,s,random_side(v))
        for i in range(10):
            yield f"random{i}", (random_side(u),s,random_side(v))

    values, keys = [], []
    for label,(a,d,b) in directions():
        atom = group.orient((a*d) @ b.T).reshape_as(param)
        atom = atom / atom.norm()
        for rms in (.0001,.0004):
            for sign in (-1,1):
                value = (param.double()+sign*rms*math.sqrt(param.numel())*atom).to(param)
                logits = torch.func.functional_call(model,{name:value},(images,))
                values.append(read(logits,labels,classes,base))
                keys.append((label,rms,sign))
    return [list(k)+v for k,v in zip(keys,torch.stack(values).tolist(),strict=True)]


def instrument(base):
    """Outer evaluator only. The base class owns all writes and the actual loss."""
    class Evaluated(base):
        def __init__(self, model, task, state, stage, book):
            super().__init__(model, task, state, stage, book)
            self.audit_task = task
            self.extra = dict(curve=[], solver=[], sensitivity=[])
            self.active = torch.zeros(self.op.optimizer.blocks, dtype=torch.long,
                                      device=self.op.optimizer.device)
            self.probe = state.rule=="Full"
            self.transition = stage+1 < state.plan["tasks"]
            self.points = []
            self.alternatives = {}
            if self.probe and self.transition:
                self.points = selected(model, self.op.optimizer)
            self.snapshot()

        @torch.no_grad()
        def snapshot(self):
            opt = self.op.optimizer
            with evaluation(self.model):
                for j in range(max(0,self.stage-1),self.stage+1):
                    x,y,classes = balanced(self.audit_task,j,opt.device)
                    score = read(self.model(x),y,classes).tolist()
                    self.extra["curve"].append([opt.calls,j,*score])

        @torch.no_grad()
        def step(self):
            opt = self.op.optimizer
            i = opt.calls
            if self.probe and ((i+1)%128==0 or i in (0,31)):
                row = measured_solutions(opt,float(self.param_groups[0]["lr"]))
                self.extra["solver"].append(dict(step=i+1, values=row))
            super().step()
            self.active += (opt.last["floor_multiplier"] > 1e-8).long()
            # A parallel first-gradient observer only needs the pre-correction
            # gradient left intact by step. Never use its radius or history.
            for name,group,j in self.points:
                g = driver(group,[j])
                seed = (opt.seed+1_000_003*self.stage+group.offset+j)%(2**32)
                self.alternatives[name] = observe(self.alternatives.get(name,{}), g,
                    torch.zeros_like(g), i, opt.steps_per_task, [seed], "H0S")
            if opt.calls in (32,self.state.batches,opt.steps_per_task//2,opt.steps_per_task):
                self.snapshot()

        @torch.no_grad()
        def finish(self):
            opt = self.op.optimizer
            self.extra["positive_floor_multiplier"] = self.active.tolist()
            if self.points:
                with evaluation(self.model):
                    sample = balanced(self.audit_task,self.stage,opt.device)
                    base = self.model(sample[0])
                    baseline = read(base,*sample[1:]).tolist()
                    self.extra["baseline"] = baseline
                    for name,group,j in self.points:
                        index = group.offset+j
                        new,e1 = factors(group.observer,j,opt.steps_per_task//10)
                        old,e0 = factors(self.alternatives[name],0,opt.steps_per_task//10)
                        seed = (self.state.job[3]*199 + self.stage*1009 + index)%(2**32)
                        scores = [] if new is None else responses(
                            self.model,sample,base,name,group,j,new,old,seed)
                        self.extra["sensitivity"].append(dict(parameter=name, block=index,
                            size=group.params[j].numel(), tail_first=e0, tail_new=e1,
                            perturbations=scores))
                    if not torch.equal(self.model(sample[0]),base):
                        raise ArithmeticError("diagnostic changed the frozen readout")
            data = super().finish()
            data["diagnostics"] = self.extra
            return data
    return Evaluated
