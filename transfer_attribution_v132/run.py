"""Post-selection derivative audit. Never expose development gradients to a choice of step."""
import gc
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

here=Path.cwd()
root=here.parent
prior=root/"transfer_direction_v131"
sys.path[:0]=[str(root),str(prior)]
from transfer_direction_v131.run import select
from transfer_pilot_v130.control import pack,write,unit,remember
from responses import panel,heldout,Vision,Text,Policy
from response_optimizer.cifar import record,strict,now


def inner(x,y):
    return float(torch.dot(x.double(),y.double()))


def policy_loss(t,data):
    x,y=data
    p=t.logits(x).softmax(-1).gather(1,y[:,:1])
    q=t.logits(x,y[:,0]).softmax(-1).gather(1,y[:,1:])
    return 1.-(p*q).mean()


def batches(t,restrict,high_precision=False):
    if isinstance(t,Vision):
        for x,y in t.seq.train.batches(t.seq.valid[0]):
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=not high_precision):
                z=t.model(x).float()
            yield len(y),F.cross_entropy(z[:,:10] if restrict else z,t.seq.lut[y])
    elif isinstance(t,Text):
        ids=t.task.valid[0]
        for j in range(0,len(ids),64):
            chunk=ids[j:j+64]
            yield len(chunk),t.task.loss(chunk)
    else:
        assert isinstance(t,Policy)
        yield len(t.dev[0][0]),policy_loss(t,t.dev[0])


def derivative(t,params,v,restrict=False,high_precision=False):
    count,total,linear=0,0.,0.
    for n,loss in batches(t,restrict,high_precision):
        total+=n*float(loss.detach())
        linear+=n*inner(pack(torch.autograd.grad(loss,params)),v)
        count+=n
    return total/count,linear/count


def diagnose(t,params,origin,x,y,train,history):
    v=y-x
    assert float(v.norm())>0
    report=dict(unit=inner(history.mean(0),v),train=inner(train,v))
    write(params,origin)
    if isinstance(t,Policy):
        # Same contexts. The exact expected reward is never used by the optimizer.
        data=t.draw(0,t.cfg["steps"]*t.cfg["batch"],t.seed)
        loss=policy_loss(t,tuple(a[:128] for a in data))
        report["exact_train"]=inner(pack(torch.autograd.grad(loss,params)),v)
    else:
        report["exact_train"]=report["train"]
    if isinstance(t,Vision):
        with strict():
            _,report["fp32_entry"]=derivative(t,params,v,True,True)
    _,report["entry"]=derivative(t,params,v,True)
    report.setdefault("fp32_entry",report["entry"])
    write(params,x)
    old,report["local"]=derivative(t,params,v,True)
    if isinstance(t,Vision):
        all_loss,report["all_classes"]=derivative(t,params,v)
    else:
        all_loss,report["all_classes"]=old,report["local"]
    report["start_loss"]=all_loss
    report["restricted_loss"]=old
    write(params,y)
    end,report["end_slope"]=derivative(t,params,v)
    report["end_loss"]=end
    report["finite"]=end-all_loss
    return report


def replay(cfg,prev,expected,number):
    kind=expected["setting"]
    seed,order=expected["seed"],expected["order"]
    setup=dict(prev,order=order,seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    started=now()
    assert kind in ("cnn","transformer","language","policy")
    if kind in ("cnn","transformer"):
        task=Vision(setup,kind)
    else:
        task=(Text if kind=="language" else Policy)(setup)
    params=task.shared+task.comp
    n=sum(p.numel() for p in task.shared)
    steps=task.train(0)
    assert steps==expected["steps"][0] and task.evaluate()[0]==expected["initial"]
    origin=pack(params)
    with strict():
        energy=remember(params,task.observe,4)
        first=panel(task)
        vectors=[pack(torch.autograd.grad(first(i),params)) for i in range(4)]
        history=torch.stack([unit(v) for v in vectors])
        raw=torch.stack(vectors).mean(0)
        del vectors,first
    print("stage",number,1,round(now()-started,2),flush=True)
    second=task.train(1)
    assert second==expected["steps"][1]
    full=pack(params)
    with strict():
        actions,proof=select(params,n,origin,full,history,energy,panel(task),cfg)
    assert proof["choices"]["direction"]==expected["choices"]["direction"]
    assert proof["certificates"]["direction"]==expected["certificates"]["direction"]
    x,y=actions["rollback"],actions["direction"]
    del actions,energy
    scores={}
    for label,point in (("rollback",x),("direction",y)):
        write(params,point)
        scores[label]=heldout(task)
        assert scores[label]==expected["scores"][label]
    # All choices and observed endpoint quantities have now been exactly matched.
    result=diagnose(task,params,origin,x,y,raw,history)
    assert torch.equal(pack(params),y)
    predicted=expected["predictions"]
    direct=predicted["direction"]["signed"]-predicted["rollback"]["signed"]
    assert abs(result["unit"]-direct)<1e-6
    assert abs(result["start_loss"]-scores["rollback"]["loss"])<2e-5
    assert abs(result["end_loss"]-scores["direction"]["loss"])<2e-5
    assert abs(result["restricted_loss"]-scores["rollback"]["restricted"])<2e-5
    return dict(pair=number,order=order,seed=seed,setting=kind,split="development",
                scores=scores,derivatives=result,seconds=now()-started,
                step=proof["choices"]["direction"]["alpha"],checks=True)


if __name__=="__main__":
    cfg=json.loads((prior/"lock.json").read_text())
    prev=json.loads((root/"transfer_pilot_v130"/"lock.json").read_text())
    plans=json.loads(Path("lock.json").read_text())
    assert cfg["frozen"] and plans["frozen"] and plans["split"]=="development"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.mha.set_fastpath_enabled(False)
    refs={i:json.loads((prior/"results"/f"pair-{i:02d}.json").read_text()) for i in range(1,11)}
    assert [i for i,r in refs.items() if r["choices"]["direction"]["alpha"]>0]==plans["pairs"]
    for i in plans["pairs"]:
        name=f"pair-{i:02d}.json"
        if Path(name).exists():
            saved=json.loads(Path(name).read_text())
            assert saved["pair"]==i and saved["checks"]
            continue
        r=replay(cfg,prev,refs[i],i)
        record(name,r)
        print("stage",i,2,round(r["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
