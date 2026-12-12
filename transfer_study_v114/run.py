"""Real-label margins are measured only on the current training panel."""
from pathlib import Path
import sys
import os
import gc
import json
import torch

OUT=Path.cwd()
sys.path[:0] = [str(OUT.parent),str(OUT.parent/"transfer_study_v104")]
from transfer_study_v104.run import ImagesStream, Language, trial as baseline
from response_optimizer.cifar import metrics, now, strict, record
from response_control.guard import MarginGuard, margins


def group(task, text):
    if text:
        blocks = [tuple(p for l in task.blocks[i:i+2] for p in (l.a,l.b))
                  for i in range(0,len(task.blocks),2)]
    else:
        model = task.model
        blocks = [tuple(model.conv1.parameters())+tuple(model.bn1.parameters())]
        blocks += [tuple(b.parameters()) for seq in
                   (model.layer1,model.layer2,model.layer3,model.layer4) for b in seq]
    assert len(blocks)==(8 if text else 9)
    assert {id(p) for b in blocks for p in b}==set(map(id,task.writable))
    return blocks


def panel(task, text):
    task.model.eval()
    if text:
        return lambda:task.scores(task.panel_ids), task.by_order[:task.stage*15]
    (x,y),=task.data.batches(task.panel_ids)
    def infer():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z = task.model(x)
        return z.float(), task.seq.lut[y]
    return infer, torch.arange(task.k, device=y.device)


@torch.no_grad()
def measure(infer):
    with strict():
        z,y = infer()
        return margins(z.float(),y)[0]


@torch.no_grad()
def equal_cost(ctrl, task, infer, proposed):
    m = measure(infer)
    with ctrl.equal_cost():
        probe = task.counterfactual()
        matched = measure(infer)
    assert torch.equal(m,measure(infer))
    active = proposed > 0.
    floor = proposed[active]*.5
    assert (m[active] >= floor).all()
    return dict(matched=probe, accepted_panel=int((m>0).sum()),
                matched_panel=int((matched>0).sum()),
                matched_missed=int((matched[active]<floor).sum()),
                matched_lost=int((matched[active]<=0).sum()))


def trial(task,setting,seed,order,arm,path,cfg):
    if arm=="base" or arm in cfg["anchors"]:
        baseline(task,setting,seed,order,arm,path,cfg)
        return
    args=cfg[setting]
    task.reset(order,seed)
    text=setting=="language"
    ctrl=MarginGuard(group(task,text), arm, cfg["max_cuts"])
    stages,matrices=[],{}
    for t in range(cfg["tasks"]):
        torch.cuda.reset_peak_memory_stats()
        begin=now()
        task.start(t)
        earlier=0
        spent=duration=0.
        audit={}
        checks=[]
        if t:
            a=now()
            ctrl.begin()
            duration+=now()-a
        steps=sum(task.epoch(ep) for ep in range(args["epochs"]))
        assert steps==args["steps"]
        if t:
            infer,old=panel(task,text)
            if arm==cfg["primary"]:
                earlier=torch.cuda.max_memory_allocated()
                a=now()
                with torch.random.fork_rng(devices=[0]):
                    audit["proposal"]=task.counterfactual()
                    proposed=measure(infer)
                spent+=now()-a
                torch.cuda.reset_peak_memory_stats()
            a=now()
            with strict():
                checks.append(ctrl.commit(infer,old))
            duration+=now()-a
            if arm==cfg["primary"]:
                earlier=max(earlier,torch.cuda.max_memory_allocated())
                a=now()
                with torch.random.fork_rng(devices=[0]):
                    audit.update(equal_cost(ctrl,task,infer,proposed))
                del proposed
                spent+=now()-a
                torch.cuda.reset_peak_memory_stats()
            ctrl.release()
            del infer,old
        if not text:
            task.read()
        seconds=now()-begin-spent
        peak=max(earlier,torch.cuda.max_memory_allocated())
        begin=now()
        for key,row in task.evaluate().items():
            matrices.setdefault(key,[]).append(row)
        if audit:
            audit["accepted"]=matrices["raw"][-1] if text else task.counterfactual()
        stages.append(dict(train=seconds,peak=peak,control=duration,checks=checks,
                           retained=0,audit=audit,evaluate=now()-begin+spent))
        record(path.name,dict(arm=arm,seed=seed,order=order,setting=setting,split="development",
                              classes=task.classes.tolist(),steps=steps,train_per_task=args["train"],
                              eval_per_task=args["dev"],trainable=args["trainable"],stages=stages,
                              matrices=matrices,endpoints={k:metrics(v) for k,v in matrices.items()}))
        print("progress",seed,setting+"-"+arm,t+1,round(seconds,2),flush=True)


def main():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    original=json.loads((OUT.parent/"transfer_study_v104"/"lock.json").read_text())
    assert all(cfg[k]==original[k] for k in ("tasks","vision","language","metric"))
    assert cfg["frozen"] and cfg["tasks"]==10 and cfg["max_cuts"]==8
    import transformers
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   transformers=transformers.__version__,gpu=torch.cuda.get_device_properties(0).name))
    for setting in ("language","vision"):
        text=setting=="language"
        task=Language(OUT.parent/"resources_v104",cfg[setting]) if text else ImagesStream(cfg[setting])
        arms=cfg["arms"]+(cfg["rank_control"] if text else cfg["anchors"])
        for i,(order,seed) in enumerate(cfg["pairs"]):
            shift=i%len(arms)
            for arm in arms[shift:]+arms[:shift]:
                path=OUT/f"{setting}-{seed}-{arm}.json"
                if path.exists():
                    obj=json.loads(path.read_text())
                    assert (order,seed,arm,"development")==(
                        obj["order"],obj["seed"],obj["arm"],obj["split"])
                    if len(obj["stages"])==10:
                        continue
                trial(task,setting,seed,order,arm,path,cfg)
        del task
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
