"""Record only summary quantities for the affine extension diagnostic."""
import gc
from functools import partial
from pathlib import Path
import torch
from split_rule import (base,cfg,setup,continuation,Agreement,ConstrainedStep,measured,Split,Plane,Step)


@torch.no_grad()
def centered(net,seq):
    _,z,y = seq.evaluate(net,1)
    blocks = z.reshape(len(z),2,-1)
    means = blocks.mean(-1)
    gap = means[:,1]-means[:,0]
    q = (blocks-means[...,None]).reshape_as(z)
    old,new = base.score(q,y)
    return dict(centered_old=old["seen"],centered_new=new["seen"],
                centered_avg=(old["seen"]+new["seen"])/2,
                old_offset=gap[:500].mean().item(),new_offset=gap[500:].mean().item(),
                separation=(gap[500:].mean()-gap[:500].mean()).item())


def pair(order,seed,inputs,arms=None):
    seq = base.Sequence(inputs,order)
    seq.fit[1] = base.ids2(seq)
    assert seq.split=="development" and [len(i) for i in seq.fit[:2]]==cfg["fit"]
    assert [len(i) for i in seq.valid[:2]]==cfg["valid"]
    print("pair",order,seed,flush=True)
    net = base.initialize(seed)
    first,memory,stat,basis,old = measured(net,seq,seed,inputs)
    start = {k:v.clone() for k,v in net.state_dict().items()}
    rows = {}
    for i,name in enumerate(arms or cfg["arms"]):
        net.load_state_dict(start)
        if name=="oblique":
            factory,step = Plane,Step
        elif name=="consensus":
            factory,step = partial(Agreement,old=old),ConstrainedStep
        else:
            factory,step = partial(Split,old=old),Step
        rows[name] = continuation(net,seq,seed,inputs,memory,basis,name,i,factory,step)
        rows[name]["counterfactual"] = centered(net,seq)
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                fit=cfg["fit"],valid=cfg["valid"],starts={"0":first},moments={"0":stat},
                origin={a:"0" for a in rows},arms=rows,external={})


if __name__=="__main__":
    import json
    setup()
    assert cfg["frozen"] and cfg["rerun_first"] and cfg["reference"]=="fogo"
    assert json.loads(Path("results/check.json").read_text())["gate"]=="pass"
    inputs = base.Images("train")
    for order,seed in cfg["pairs"]:
        name = f"pair-{order}.json"
        if not (Path("results")/name).exists():
            base.write(name,pair(order,seed,inputs))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
