"""Identical T1 origins and isolated T2 branches on paired development streams."""
import copy
import gc
import json
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"transfer_matrix_v166f"))
from runner import base, cfg, study, setup, first_task, competition
from allocation import Inputs
from motion import Action, ConstrainedStep


def first(net, seq, seed, inputs):
    low = study.low
    try:
        study.low = Inputs(study.high,len(base.group_weights(net))+1,seed,cfg)
        record, memory, stat = first_task(net,seq,seed,inputs)
        t0 = base.now()
        basis, record["law"] = study.low.finish()
        stat["input_seconds"] = base.now()-t0
        stat["total_seconds"] += stat["input_seconds"]
        stat["input_bytes"] = sum(v.numel()*v.element_size() for v in basis)
        stat["bytes"] += stat["input_bytes"]
    finally:
        study.low = low
        base.poly = study.high
    return record,memory,stat,basis


def origin(net, seq, seed, inputs, order):
    cache = root/cfg.get("origin_dir",cfg["series"])/"cache"/f"state-{order}.pt"
    identity = dict(seed=seed,order=order,classes=seq.classes[:2].tolist(),split=seq.split)
    if cfg.get("reuse",False):
        prior = json.loads((cache.parent.parent/"lock.json").read_text())
        for key in ("rate","rank","gamma","nu","steps","batch","epochs","dataset","rho",
                    "fit","valid","clip","omega_seed","probe_batches","microbatch","input_size"):
            assert cfg[key] == prior[key],key
        d = torch.load(cache,weights_only=True,map_location="cuda:0")
        assert d["identity"] == identity
        base.expand(net,0,seed)
        base.expand(net,10,seed)
        net.load_state_dict(d["weights"])
        base.poly = study.high
        return d["boundary"]
    boundary = first(net,seq,seed,inputs)
    if cfg.get("cache"):
        tmp = cache.with_suffix(".part")
        torch.save(dict(identity=identity,weights=net.state_dict(),boundary=boundary),tmp)
        assert tmp.stat().st_size < cfg["bounds"]["records"]
        tmp.replace(cache)
    return boundary


@torch.no_grad()
def audit(net,seq,record):
    # Only the evaluator sees old holdout inputs. No threshold, score or gradient is returned to training.
    _,z,y = seq.evaluate(net,1)
    assert all(all(a[k]==b[k] for k in a) for a,b in zip(base.score(z,y),record["score"]))
    gap = z[:,10:].amax(1) - z[:,:10].amax(1)
    good = (z[:500,:10].argmax(1)==y[:500], z[500:,10:].argmax(1)==y[500:]-10)
    m = gap[500:,None] - gap[None,:500]
    weight = (m>0).double() + .5*(m==0).double()
    valid = good[1][:,None] & good[0][None,:]
    assert valid.any()
    return dict(pair_score=100*(weight*valid).mean().item(),
                conditional_auc=100*weight[valid].mean().item(),
                conditional_count=valid.sum().item())


def continuation(net,seq,seed,inputs,memory,basis,name,index,factory,step):
    net.zero_grad(set_to_none=True)
    torch.manual_seed(seed+1)
    rule = factory(name,cfg,basis,seed,net)
    opt = step(net,seed,memory,rule)
    r = base.run_phase(net,seq,1,opt,seed,f"block{index}",inputs)
    r["diagnostics"] = opt.telemetry()
    r["action"] = rule.summary()
    r["competition"] = competition(net,seq,r["score"])
    r["audit_pair"] = audit(net,seq,r)
    return r


def pair(order,seed,inputs,factory,step):
    seq = base.Sequence(inputs,order)
    seq.fit[1] = base.ids2(seq)
    assert seq.split == "development" and [len(i) for i in seq.fit[:2]] == cfg["fit"]
    assert [len(i) for i in seq.valid[:2]] == cfg["valid"]
    print("pair",order,seed,flush=True)
    net = base.initialize(seed)
    record,memory,stat,basis = origin(net,seq,seed,inputs,order)
    start = copy.deepcopy(net.state_dict())
    arms = {}
    for j,name in enumerate(cfg["arms"]):
        net.load_state_dict(start)
        arms[name] = continuation(net,seq,seed,inputs,memory,basis,name,j,factory,step)
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                fit=cfg["fit"],valid=cfg["valid"],starts={"0":record},moments={"0":stat},
                origin={a:"0" for a in arms},arms=arms,external={})


def run(factory=Action,step=ConstrainedStep):
    setup()
    assert cfg["frozen"] and cfg["reference"]=="fogo"
    assert json.loads(Path("results/check.json").read_text())["gate"]=="pass"
    inputs = base.Images("train")
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,pair(order,seed,inputs,factory,step))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
