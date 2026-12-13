"""One cumulative rotation. Lock all training decisions before any paired readout."""
import math
import runpy

import numpy as np
import torch

from project import ROOT, Budget, project, envelope, new_cut, values, violation, breakdown

ref = runpy.run_path(str(ROOT/"transfer_pressure_v150/train.py"))
from step import source, now, flat, write, dot, norm
from scoring import readout, measuring, batches


def conditional(t):
    """Old-label conditional distillation on fitted new inputs only."""
    h = [torch.zeros_like(p) for p in t.matrices]
    ids = ref["columns"](t)
    with measuring(t):
        for x, y in ref["examples"](t, t.matched):
            q = t.teacher(x, y).float().index_select(1,ids)
            mass = q.sum(1,keepdim=True)
            assert (mass>0).all()
            z = t.predict(x,y)[0].float().index_select(1,ids)
            loss = -((q/mass)*z.log_softmax(1)).sum()/len(t.matched)
            for acc,grad in zip(h,torch.autograd.grad(loss,t.matrices)):
                acc.add_(grad)
    return flat(h)


@torch.no_grad()
def reference(t, ids):
    with measuring(t):
        obs = [values(z.float(),y) for z,y in batches(t,ids)]
    return tuple(torch.cat(items) for items in zip(*obs))


def risk(t, ids, baseline, mode, need_grad):
    """One pass in minibatches. Store only an aggregate gradient, never one per input."""
    margin0, ok0, ce0 = baseline
    chunks, count = [], 0
    grads = [torch.zeros_like(p) for p in t.matrices] if need_grad else None
    with torch.set_grad_enabled(need_grad), measuring(t):
        for z,y in batches(t,ids):
            cur = slice(count,count+len(y))
            m,ok,ce = values(z.float(),y)
            v = violation(m,margin0[cur],ok0[cur],t.cfg["keep"])
            value = v.square() if mode=="point" else ce-ce0[cur]
            chunks.append(value.detach())
            if need_grad:
                g = torch.autograd.grad(value.sum()/len(ids),t.matrices)
                for target,u in zip(grads,g):
                    target.add_(u)
            count += len(y)
    assert count==len(ids)
    scalar = float(torch.cat(chunks).double().mean())
    residual = math.sqrt(scalar) if mode=="point" else max(0.,scalar)
    assert math.isfinite(residual)
    if residual==0 or not need_grad:
        return residual, None
    return residual, flat(grads)/(2*residual if mode=="point" else 1.)


class Endpoint:
    def __init__(self,t,ids):
        self.t, self.ids = t,ids
        self.cfg = t.cfg
        self.w = flat(t.matrices)
        self.d = self.w-t.anchor[t.mask]
        self.baseline = reference(t,ids)
        a,g = ref["signals"](t)
        h = conditional(t)
        self.targets = [a,g,h]
        b = ref["pressure"](t,ids,True)[1]
        problem = Budget(t.matrices,self.d,t.cfg["angle"],t.steps%2==0,a,g,b)
        self.axes = problem.axes
        raw, detail_raw = problem.choose("raw")
        lin, detail_lin = problem.choose("budget")
        self.radius = norm(raw)
        assert self.radius>0 and torch.equal(self.w,flat(t.matrices))
        self.center = raw.cpu().numpy()/self.radius
        self.cap = problem.length.cpu().numpy()/self.radius
        self.rows = [envelope(self.axes,grad,t.cfg["angle"]) for grad in self.targets]
        self.evidence = dict(reference_radius=self.radius, planes=len(raw),
                             raw=detail_raw, linear=detail_lin)
        self.x = {"base":np.zeros_like(self.center)}
        for name,val in (("raw",self.center), ("linear",lin.cpu().numpy()/self.radius)):
            _, checks = self.make(val)
            self.x[name] = val if self.safe(checks,2) else self.x["base"]
            self.evidence[name+"_valid"] = self.safe(checks,2)

    def coord(self, x):
        return torch.as_tensor(x*self.radius,device=self.w.device)

    def make(self,x):
        chord = self.coord(x)
        weight = self.w+self.axes.change(chord).float()
        real = weight-self.w
        a,g,h = [dot(v,real) for v in self.targets]
        length = norm(real)
        target = norm(chord)
        assert torch.isfinite(weight).all()
        return weight, dict(teacher=a,native=g,conditional=h,length=length,target=target,
            relative=length/self.radius, active=int((chord!=0).sum()),
            error=abs(length-target)/max(self.radius,1.e-30),
            norm_error=abs(norm(self.d.double()+real)-norm(self.d))/max(norm(self.d),1.e-30))

    @staticmethod
    def safe(info,count):
        return all(info[k]<=0 for k in ["teacher","native","conditional"][:count])

    def solve(self,center,rows,n):
        x,s = project(center,self.cap,rows)
        # Projection onto a set containing 0 is nonexpansive relative to 0.
        bound = np.linalg.norm(center)
        length = np.linalg.norm(x)
        if length>bound:
            x *= bound/length
        wt, checks = self.make(x)
        s["solver_error"] = s.pop("error")
        s.update(checks)
        s["valid"] = (max(s["solver_error"],s["error"])<=self.cfg["feasibility"]
                      and self.safe(checks,n))
        return x,wt,s

    def refine(self,guard,n,mode):
        rows = self.rows[:n]
        path = []
        current = guard
        best,best_key,selected = guard, None, 0
        reason = "limit"
        point = None
        try:
            for j in range(self.cfg["cuts"]+1):
                if j==0:
                    wt, _ = self.make(current)
                else:
                    current,wt,point = self.solve(guard,rows,n)
                    if not point["valid"]:
                        path.append(dict(index=j,solver=point))
                        reason = "invalid"
                        break
                write(self.t.matrices,wt)
                residual,grad = risk(self.t,self.ids,self.baseline,mode,j<self.cfg["cuts"])
                distance = float(np.linalg.norm(current-guard))
                path.append(dict(index=j,solver=point,violation=residual,distance=distance))
                if best_key is None or (residual,distance)<best_key:
                    best, best_key, selected = current, (residual,distance), j
                if residual==0:
                    reason = "met"
                    break
                if grad is None:
                    break
                jac = self.axes.tangent(grad,self.coord(current))
                row = new_cut(residual,jac.cpu().numpy()*self.radius,current)
                if row is None:
                    reason = "nonseparating"
                    break
                rows.append(row)
        finally:
            write(self.t.matrices,self.w)
        return best, dict(selected=selected,stop=reason,path=path)

    def decide(self):
        guards = {}
        for n in (2,3):
            x,_,s = self.solve(self.center,self.rows[:n],n)
            guards[n] = x if s["valid"] else self.x["base"]
            self.evidence["guard"+str(n)] = s
        self.x["guard"] = guards[3]
        for arm,count,mode in (("mean",3,"average"), ("margin",2,"point"), ("joint",3,"point")):
            start = now()
            self.x[arm], self.evidence[arm] = self.refine(guards[count],count,mode)
            self.evidence[arm]["seconds"] = now()-start
        size = np.linalg.norm(guards[3])
        ratio = np.linalg.norm(self.x["joint"])/size if size>0 else 0.
        assert ratio<=1.+1.e-10
        self.x["matched"] = ratio*guards[3]
        self.evidence["match_ratio"] = float(ratio)
        assert set(self.x)==set(self.cfg["arms"])
        assert torch.equal(flat(self.t.matrices),self.w)
        locked, facts = {}, {}
        for name in self.cfg["arms"]:
            wt,info = self.make(self.x[name])
            if name not in ("base","raw","linear","margin"):
                assert self.safe(info,3)
            assert info["error"]<1.e-5 and info["norm_error"]<1.e-5
            locked[name],facts[name] = wt,info
        self.evidence["actions"] = facts
        self.evidence["different"] = {k:not torch.equal(w,locked["joint"]) for k,w in locked.items()}
        return locked, self.evidence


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
    parts = (t.check[:len(t.check)//2], t.check[len(t.check)//2:])
    assert set(parts[0].tolist()).isdisjoint(parts[1].tolist())
    assert set(t.fit.tolist()).isdisjoint(t.check.tolist())
    t0 = now()
    obj = Endpoint(t,parts[0])
    t1 = now()
    states,plan = obj.decide()
    plan.update(setup_seconds=t1-t0, decision_seconds=now()-t0)
    del obj
    print("locked",i,round(now()-start,1),flush=True)
    baseline = None
    scores = {}
    for arm,w in states.items():
        write(t.matrices,w)
        stats,current = readout(t,parts,baseline)
        if baseline is None:
            baseline = current
        for k,obs in current.items():
            stats[k]["boundary"] = breakdown(*obs[:2],*baseline[k][:2],cfg["keep"])
        scores[arm] = stats
    write(t.matrices,states["base"])
    return dict(i=i,kind=t.kind,order=t.order,seed=t.seed,split="development",initial=t.initial,
                arms=scores,plan=plan,steps=t.steps,seconds=now()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    source["execute"](run)
