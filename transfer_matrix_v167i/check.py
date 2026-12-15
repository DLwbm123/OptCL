"""Numerical and state-transfer checks only. No dataset access, no accuracy estimates."""
import copy

import json
import math
from pathlib import Path
import torch
from torch import nn

from history import (base,root,cfg,configure,transition,AllExits,History,MultiStep,Plane,Step,
                     basis,state,flat,tr,sq,dot,norm)
from plane import solve_both,factors


def lock_check():
    prior = json.loads((root/cfg["parent"]/"lock.json").read_text())
    for k in ("rate","rank","gamma","nu","rho","omega_seed","current_seed","random_seed",
              "lambda","cap","window","rates","epochs","batch","clip","upstream","eps_curv",
              "input_size","probe_batches","microbatch","dataset","primary","reference"):
        assert prior[k]==cfg[k],k
    rows = cfg["official"]["pairs"]
    assert len(rows)==4 and cfg["tasks"]==10
    orders,seeds = map(set,zip(*rows))
    assert len(orders)==len(seeds)==2
    assert set(map(tuple,rows))=={(o,s) for o in orders for s in seeds}
    assert not orders.intersection(o for o,s in prior["pairs"])
    assert not seeds.intersection(s for o,s in prior["pairs"])
    assert set(map(tuple,cfg["queue"]))=={(m,p) for m in (0,1) for p in range(4)}
    assert all(sorted(a)==[0,1] for a in cfg["arms_by_pair"])


def dense_check():
    # KKT solve in coordinates perpendicular to the current subspace.
    spec = dict(dtype=torch.float64)
    rand = lambda *size:torch.randn(*size,**spec)
    errors = []
    for k in (1,2,9):
        frame = basis(rand(12,12))
        c,p = frame[:,:3],frame[:,3:]
        v0 = [basis(rand(12,3)) for _ in range(k)]
        if k>1:
            v0[-1] = v0[0]
        v = torch.cat(v0,1)/math.sqrt(k)
        g,x,d = rand(4,12),rand(4,12),rand(4,k*3)/math.sqrt(k)
        b,a = factors(v,c,1.)
        z,r,_ = solve_both(g,x,v,d,c,b,a,1e8)
        v1 = p.T@v
        mat = torch.kron(torch.eye(4,**spec),(torch.eye(9,**spec)+v1@v1.T).contiguous())
        grad = (g@p).reshape(-1,1)
        full = torch.cat((torch.cat((mat,grad),1),torch.cat((grad.T,grad.new_zeros(1,1)),1)),0)
        vec = torch.cat((-(r@v1.T).flatten(),grad.new_zeros(1)))
        ref = torch.linalg.solve(full,vec)[:-1].reshape(4,9)@p.T
        errors.extend((norm(z-ref).item(),norm(z@c).item(),dot(g,z).abs().item()))
        capped,_,_ = solve_both(g,x,v,d,c,b,a,.35)
        assert norm(capped)<=.35*norm(x)+1e-10
        assert sq(r+capped@v)+sq(capped)<=sq(r)+1e-10
    assert max(errors)<1e-10
    return max(errors)


class Tiny(nn.Module):
    def __init__(self,k,width=20):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(16,16,bias=False) for _ in range(width)])
        self.fc = nn.Linear(16,10*(k+1))

    def forward(self,x):
        return self.fc(torch.stack([p(x) for p in self.blocks]).mean(0))


def tiny_bank(k,width):
    def space(*shape):
        return basis(torch.randn(*shape,8,device="cuda"))
    v = [torch.cat([space(width,16) for _ in range(k)],-1),
         torch.cat([space(16) for _ in range(k)],-1)]
    u = space(k,width,16)
    t = torch.randn(k,width,8,16,device="cuda")*.002
    d = torch.randn(width,16,k*8,device="cuda")*.002 if k>1 else torch.zeros_like(v[0])
    return History(k-1,[state(u,u,t)],v,[d])


class Synthetic:
    def __init__(self):
        self.train = self
        self.fit = [0,1]
        self.lut = torch.arange(20,device="cuda")

    def batches(self,i,seed):
        assert i==1
        for _ in range(6):
            yield torch.randn(128,16,device="cuda"),10+torch.arange(128,device="cuda")%10


def shape_check(width):
    cfg["steps"] = [40,40]
    errors = []
    for k in (1,2,9):
        net = Tiny(k,width).cuda()
        bank = tiny_bank(k,width)
        opt = MultiStep(net,25,bank.left,AllExits(net,bank,25,k))
        sig = opt.signatures()
        if k==1:
            other = copy.deepcopy(net)
            prev = Step(other,25,[tuple(z[0] for z in g) for g in bank.left],
                        Plane("oblique",cfg,bank.right,25,other))
        for _ in range(40):
            for p in net.parameters():
                if p.grad is None:
                    p.grad = torch.empty_like(p)
                p.grad.normal_(std=.01)
            for p in net.fc.parameters():
                p.grad[:-10].zero_()
            if k==1:
                for a,b in zip(net.parameters(),other.parameters()):
                    if b.grad is None:
                        b.grad = torch.empty_like(b)
                    b.grad.copy_(a.grad)
                prev.step()
            opt.step()
        check = opt.verify(sig)
        assert check["history_count"]==k and check["prior_rank"]==k*8
        errors.append(check["signature_error"])
        if k==1:
            diff = max((a-b).abs().max().item() for a,b in zip(net.parameters(),other.parameters()))
            assert diff<1e-6
            bank = transition(net,Synthetic(),k,25,opt,bank)
            assert bank.tasks==2 and bank.left[0][0].shape==(2,width,16,8)
            assert torch.count_nonzero(bank.debt[0][...,8:])==0
            assert torch.equal(bank.debt[0][...,:8],opt.rule.debt[0])
            assert torch.equal(bank.left[0][2][0],opt.history[0][2][0])
        del opt
    return diff,max(errors)


def count_check(width):
    from history import first_step
    cfg["steps"] = [3,3]
    net = Tiny(0,width).cuda()
    opt = first_step(net,25)
    for _ in range(3):
        for p in net.parameters():
            p.grad = torch.randn_like(p)*.01
        opt.step()
    _,stats = base.poly.finish()
    assert stats["count"]==3*(width+1) and base.poly.calls==6
    return stats["count"]


if __name__=="__main__":
    lock_check()
    configure("official")
    torch.manual_seed(670105)
    dense = dense_check()
    counts = [count_check(m) for m in (20,49)]
    checks = [shape_check(m) for m in (20,49)]
    single,carry = [max(v) for v in zip(*checks)]
    from visions import initialize
    from history import auxiliaries
    coverage = []
    for kind in cfg["models"]:
        net = initialize(kind,125,base)
        base.expand(net,0,125)
        net.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = net(torch.randn(2,3,96,96,device="cuda")).float().square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        channels = sum(base.group_weights(net),[])+auxiliaries(net)+[p for n,p in net.named_parameters()
                    if p.ndim==1 and not n.startswith("fc.")]+list(net.fc.parameters())
        assert len(channels)==len(set(channels)) and set(channels)==set(net.parameters())
        coverage.append([sum(map(len,base.group_weights(net))),len(auxiliaries(net))])
        del net
    assert coverage==[[20,0],[49,2]]
    result = dict(coverage=coverage,counts=counts,gate="pass",dense_max_error=dense,one_exit_max_change=single,
                  signature_max_error=carry,exit_counts=[1,2,9],image_data_used=False)
    base.write("supplement.json" if Path("results/check.json").exists() else "check.json",result)
    print(result)
