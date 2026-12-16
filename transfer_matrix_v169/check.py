"""Validate grouped algebra, graph replay, and old writes. No images or data scores."""
import os
import json
import copy
import importlib.util
from pathlib import Path
import torch
from backend import cfg,configure,root,base,first_step,basis,state,tr
from stepper import Update,Bank,PATH
from path_checks import validate,prepare
from streams import layout
from signed import SignedStep,Prices
from finite_step import finite
from inside import solve


def prior_test_module():
    src=importlib.util.spec_from_file_location("validation",root/"transfer_matrix_v167i"/"check.py")
    module=importlib.util.module_from_spec(src)
    src.loader.exec_module(module)
    return module


def dense():
    torch.manual_seed(119811)
    errs=[]
    draw=lambda *s:torch.randn(*s,dtype=torch.float64)
    orth=lambda *s:torch.linalg.qr(draw(*s)).Q
    for k,m,n,r in [(1,7,16,6),(3,8,17,4),(9,16,32,8)]:
        x=draw(3,m,n)
        g=-x+.3*draw(3,m,n)
        c=orth(3,n,r)
        v,l=orth(k,3,n,r),orth(k,3,m,r)
        for scale in [0.,1.,20.]:
            w=scale*draw(k,3,m,n)
            d=w@v
            f=tr(l)@w
            y,info=solve(x,g,c,l,f,v,d,"inside")
            z,_=solve(x,g,c,l,f,v,d,"length")
            expected=torch.stack([finite(x[i],g[i],v[:,i],l[:,i],d[:,i],f[:,i],c[i]) for i in range(3)])
            errs.extend([(expected-y).abs().max().item(),info[...,9:].abs().max().item(),
                    (y.norm(dim=(-2,-1))-z.norm(dim=(-2,-1))).abs().max().item()])
    assert max(errs)<1e-9
    return max(errs)


def bank_fixed(k,prior):
    bank=prior.tiny_bank(k,20)
    u=basis(torch.randn(k,1,7,6,device="cuda"))
    t=torch.randn(k,1,6,16,device="cuda")*.002
    left=list(bank.left)+[state(u,u,t)]
    v=torch.cat([basis(torch.randn(1,16,6,device="cuda")) for _ in range(k)],-1)
    right=list(bank.right[:-1])+[v]
    drift=list(bank.debt)+[torch.randn(1,7,6*k,device="cuda")*.002]
    return Bank(k-1,left,right,drift)


def run():
    phase=json.loads(Path("phase"+os.environ["ROUND"]+".json").read_text())
    prior=prior_test_module()
    old_lock=json.loads((root/cfg["parent"]/"lock.json").read_text())
    for k in ("rate","rank","gamma","nu","rho","omega_seed","current_seed","random_seed",
              "lambda","cap","window","rates","epochs","batch","clip","upstream","eps_curv",
              "input_size","probe_batches","microbatch","primary","reference"):
        assert cfg[k]==old_lock[k]
    jobs=[tuple(j) for slot in phase["slots"].values() for j in slot["work"]]
    assert len(set(jobs))==len(jobs)
    assert phase["frozen"] and phase["split"] in ("cal","decision","development")
    error=dense()
    path_error=validate()
    configure("development")
    cfg["steps"]=[42,42]
    torch.manual_seed(436172)
    diff=[]
    fixed=[]
    for k in (0,1,9):
        orig=prior.Tiny(k,20).cuda()
        alt=copy.deepcopy(orig)
        if k:
            bank=prior.tiny_bank(k,20)
            old=SignedStep(orig,27,bank.left,Prices(orig,bank,27,k,dict(rule="signed",aux=.25)))
            copy_bank=copy.deepcopy(Bank(k-1,bank.left,bank.right,bank.debt))
        else:
            old=first_step(orig,27)
            copy_bank=None
        new=Update(alt,layout(alt,False),copy_bank,k,27,"previous")
        for _ in range(42):
            for p,q in zip(orig.parameters(),alt.parameters()):
                if p.grad is None:
                    p.grad=torch.empty_like(p)
                    q.grad=torch.empty_like(q)
                p.grad.normal_(std=.01)
                q.grad.copy_(p.grad)
            for model in [orig,alt]:
                for p in model.fc.parameters():
                    p.grad[:-10].zero_()
            old.step()
            new.step()
        new.verify(42)
        diff.append(max((p-q).abs().max().item() for p,q in zip(orig.parameters(),alt.parameters())))
        del orig,alt,old,new
    assert max(diff)<1e-6,diff
    for k in (1,3):
        for rule in sorted(set(phase["arms"].values())-{"reference"}):
            model=prior.Tiny(0,20).cuda()
            model.fc=torch.nn.Linear(16,7).cuda()
            store=prepare(bank_fixed(k,prior))
            update=Update(model,layout(model,True),store,k,42,rule)
            for _ in range(42):
                for p in model.parameters():
                    if p.grad is None:
                        p.grad=torch.empty_like(p)
                    p.grad.normal_(std=.01)
                update.step()
            z=update.verify(42)
            assert z["stored"]==21 and not z["added"]
            fixed.append(z["signature"])
            del model,update
    for rule in sorted(set(phase["arms"].values())&PATH):
        k=9
        model=prior.Tiny(k,20).cuda()
        data=prior.tiny_bank(k,20)
        store=prepare(Bank(k-1,data.left,data.right,data.debt))
        update=Update(model,layout(model,False),store,k,42,rule)
        for _ in range(42):
            for p in model.parameters():
                if p.grad is None:
                    p.grad=torch.empty_like(p)
                p.grad.normal_(std=.01)
            for p in model.fc.parameters():
                p.grad[:-10].zero_()
            update.step()
        z=update.verify(42)
        assert z["added"]==1 and z["stored"]==20 and len(z["paths"])==1
        del model,update
    result=dict(gate="pass",image_access=False,comparison=diff,fixed_error=max(fixed),
                dense_error=error,path_error=path_error,planned=len(jobs))
    base.write("check-"+os.environ["ROUND"]+".json",result)
    print(result,flush=True)


if __name__=="__main__":
    run()
