"""One endpoint decision. Fit labels and the first, unlabeled probe half may influence it."""
import torch
from torch.nn import functional as F

from budget import Budget, interference
from step import source, now, flat, write, dot, norm
from scoring import readout, measuring, batches


def columns(t):
    if t.text:
        return t.task.by_order[:15].sort().values
    return torch.arange(10, device=t.matrices[0].device)


def examples(t, ids):
    if t.text:
        for i in range(0,len(ids),60):
            yield ids[i:i+60], None
    else:
        for x,y in t.task.seq.train.batches(ids):
            yield x,t.task.seq.lut[y]


def signals(t):
    a,g = [[torch.zeros_like(p) for p in t.matrices] for _ in range(2)]
    with measuring(t):
        for x, y in examples(t,t.matched):
            q = t.teacher(x,y)
            raw, labels = t.predict(x,y)
            z = raw.float()
            teacher = -(z.log_softmax(1)[:,:q.shape[1]]*q).sum()
            native = (F.cross_entropy(z,labels,reduction="sum") if t.text else
                      F.cross_entropy(z[:,10:],labels-10,reduction="sum"))
            for i,(storage,obj) in enumerate(((a,teacher),(g,native))):
                grads = torch.autograd.grad(obj/len(t.matched),t.matrices,retain_graph=i==0)
                for p,v in zip(storage,grads):
                    p.add_(v)
    return flat(a),flat(g)


def pressure(t, ids, deriv=False):
    # The group is known from task 1. No labels of the probe enter the score.
    old = columns(t)
    grads = [torch.zeros_like(p) for p in t.matrices] if deriv else None
    value = 0.
    with torch.set_grad_enabled(deriv), measuring(t):
        for z,_ in batches(t,ids):
            costs = interference(z.float(), old)
            value += float(costs.detach().double().sum())/len(ids)
            if deriv:
                for p,d in zip(grads, torch.autograd.grad(costs.sum()/len(ids), t.matrices)):
                    p.add_(d)
    return value, flat(grads) if deriv else None


def choose(t, ids):
    first = now()
    p, origin = t.matrices, t.anchor[t.mask]
    w = flat(p)
    a,g = signals(t)
    before,b = pressure(t,ids,True)
    selector = Budget(p,w-origin,t.cfg["angle"],t.steps%2==0,a,g,b)
    assert torch.equal(flat(p),w)
    ready = now()
    candidates, evidence, solvers = {}, {}, {}
    def proposal(name, x):
        d = selector.axes.change(x)
        weight = w+d.float()
        actual = weight-w
        cost = dot(b,actual)
        teacher = dot(a,actual)
        step = dot(g,actual)
        assert torch.isfinite(weight).all()
        keep = teacher <= 0 and step <= 0
        try:
            write(p,weight)
            measured = pressure(t,ids)[0]
        finally:
            write(p,w)
        evidence[name] = dict(valid=keep, length=norm(actual), projected=cost, native=step, teacher=teacher,
                              expected=norm(d), pressure=measured, change=measured-before,
                              remainder=measured-before-cost)
        candidates[name] = weight if keep else w
        return keep and measured <= before

    def select(name, mode, k=0.):
        x,s = selector.choose(mode,k)
        solvers[name] = s
        ok = proposal(name,x)
        return x,ok

    raw,_ = select("raw","raw")
    proposal("half",selector.half*raw)
    select("local","local")
    _,passed = select("linear","budget")
    choices = {"base":w, **candidates}
    choices["reject"] = candidates["linear"] if passed else w
    primary = "linear" if passed else "base"
    details = evidence["linear"]
    if not passed and details["change"]>0 and details["length"]>0:
        k = max(0., details["remainder"]/details["length"]**2)
        _,ok = select("repair","budget",k)
        if ok:
            primary = "repair"
    choices["corrected"] = candidates[primary] if primary!="base" else w
    assert list(choices)==t.cfg["arms"]
    assert torch.equal(w,flat(p))
    if primary!="base":
        assert evidence[primary]["change"]<=0 and evidence[primary]["valid"]
    finish = now()
    return choices, dict(evidence=evidence, solvers=solvers, pressure=before, primary=primary,
                    changed=not torch.equal(choices["corrected"],w),
                    corrected=not torch.equal(choices["corrected"],choices["reject"]),
                    learn_seconds=ready-first, all_seconds=finish-first)


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    t = source["Task"](i,cfg)
    t.start()
    print("ready", i, round(now()-start,1),flush=True)
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps and all(int(t.opt.state[p]["step"])==j for p in t.ps)
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    else:
        anchor = t.anchor.split([p.numel() for p in t.ps])
        lookup = {id(p):base.view_as(p) for p,base in zip(t.ps,anchor)}
        assert all(torch.equal(q[:10],lookup[id(q)][:10]) for q in t.model.fc.parameters())
    del t.opt
    parts = (t.check[:len(t.check)//2],t.check[len(t.check)//2:])
    assert set(parts[0].tolist()).isdisjoint(parts[1].tolist())
    assert set(t.matched.tolist()).isdisjoint(t.check.tolist())
    states,plan = choose(t,parts[0])
    print("locked",i,round(now()-start,1),flush=True)
    ref,cache = None,{}
    scores = {}
    for arm,w in states.items():
        if id(w) not in cache:
            write(t.matrices,w)
            ans,cur = readout(t,parts,ref)
            if ref is None:
                ref = cur
            probe,check = [pressure(t,ids)[0] for ids in parts]
            cache[id(w)] = dict(scores=ans,probe=probe,check=check)
        scores[arm] = cache[id(w)]
    assert scores["corrected"]["probe"]<=scores["base"]["probe"]
    assert scores["reject"]["probe"]<=scores["base"]["probe"]
    write(t.matrices,states["base"])
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",initial=t.initial,
                arms=scores,plan=plan,steps=t.steps,seconds=now()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
