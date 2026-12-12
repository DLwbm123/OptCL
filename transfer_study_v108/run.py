"""Per-step bilinear correction of dense weights and fixed-rank products."""
from pathlib import Path
import sys
import gc
import json
import os
import torch
from torch import nn

OUT=Path.cwd()
sys.path[:0]=[str(OUT.parent),str(OUT.parent/"transfer_study_v104")]
from transfer_study_v104.run import Language,ImagesStream,trial as baseline
from response_optimizer.cifar import metrics,now,record
from response_control.bilinear import Bilinear,measure


def signature(task,text,ce):
    task.model.eval()
    if text:
        z,y=task.scores(task.panel_ids)
    else:
        batch,=task.data.batches(task.panel_ids)
        x,y=batch
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=task.model(x)
        y=task.seq.lut[y]
    return measure(z,y,ce)


class Apply:
    """Record the last applied update of each epoch, without synchronizing every step."""
    def __init__(self,ctrl,interval):
        self.ctrl=ctrl
        self.interval=interval
        self.n=0
        self.checks=[]

    def __call__(self,optimizer,args,kw):
        self.n+=1
        boundary=(self.n%self.interval==0)
        if self.ctrl.mode!="epoch" or boundary:
            report=self.ctrl.commit(audit=boundary)
            if boundary:
                self.checks.append(report)


def trial(task,setting,seed,order,arm,path,cfg):
    if arm in cfg["anchors"]:
        baseline(task,setting,seed,order,arm,path,cfg)
        return
    args=cfg[setting]
    task.reset(order,seed)
    text=setting=="language"
    layers=task.blocks if text else [l for l in task.model.modules() if isinstance(l,nn.Conv2d)]
    assert len(layers)==(16 if text else 20)
    ctrl=Bilinear(layers,cfg["width"],arm) if arm!="base" else None
    stages,matrices=[],{}
    interval=args["steps"]//args["epochs"]
    for t in range(cfg["tasks"]):
        torch.cuda.reset_peak_memory_stats()
        begin=now()
        task.start(t)
        hook=probe=None
        if ctrl:
            ctrl.start()
            if t:
                callback=Apply(ctrl,interval)
                hook=task.opt.register_step_post_hook(callback)
        steps=earlier=0
        spent=0.
        for ep in range(args["epochs"]):
            steps+=task.epoch(ep)
            if t and ep==0:
                earlier=torch.cuda.max_memory_allocated()
                start=now()
                with torch.random.fork_rng(devices=[0]):
                    probe=task.counterfactual()
                spent=now()-start
                torch.cuda.reset_peak_memory_stats()
        assert steps==args["steps"]
        updates=0
        checks=[]
        if hook:
            hook.remove()
            assert callback.n==steps and len(callback.checks)==args["epochs"]
            updates=callback.n if arm!="epoch" else len(callback.checks)
            checks=callback.checks
        memory={}
        if ctrl:
            memory=ctrl.finish(lambda:signature(task,text,arm=="ce"),seed*100+t,remember=t<9)
        if not text:
            task.read()
        training=now()-begin-spent
        peak=max(earlier,torch.cuda.max_memory_allocated())
        start=now()
        for name,row in task.evaluate().items():
            matrices.setdefault(name,[]).append(row)
        stages.append(dict(train=training,peak=peak,checks=checks,updates=updates,remember=memory,
                           retained=ctrl.memory_bytes if ctrl else 0,probe=probe,
                           evaluate=now()-start+spent))
        record(path.name,dict(arm=arm,seed=seed,order=order,setting=setting,split="development",
                              classes=task.classes.tolist(),steps=steps,train_per_task=args["train"],
                              eval_per_task=args["dev"],trainable=args["trainable"],stages=stages,
                              matrices=matrices,endpoints={k:metrics(v) for k,v in matrices.items()}))
        print("progress",seed,setting+"-"+arm,t+1,round(training,2),flush=True)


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
    assert cfg["frozen"] and cfg["tasks"]==10 and cfg["width"]==16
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
