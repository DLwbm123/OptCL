"""Per-step correction at unchanged first-order gain with a shared radius."""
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
from response_control.step_budget import Controller


def trial(task,setting,seed,order,arm,path,cfg):
    if arm in cfg["anchors"]:
        baseline(task,setting,seed,order,arm,path,cfg)
        return
    args=cfg[setting]
    task.reset(order,seed)
    text=setting=="language"
    layers=task.blocks if text else [l for l in task.model.modules() if isinstance(l,nn.Conv2d)]
    assert len(layers)==(16 if text else 20)
    ctrl=Controller(layers,arm) if arm!="base" else None
    stages,matrices=[],{}
    interval=args["steps"]//args["epochs"]
    for t in range(cfg["tasks"]):
        torch.cuda.reset_peak_memory_stats()
        begin=now()
        task.start(t)
        probe=None
        if ctrl:
            ctrl.start(task.opt,interval)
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
        memory={}
        if ctrl:
            if t:
                assert ctrl.count==steps and len(ctrl.checks)==args["epochs"]
                updates=ctrl.count
                checks=ctrl.checks
            lengths=task.lengths[torch.as_tensor(task.panel_ids,device=task.device)] if text else None
            memory=ctrl.finish(task.observe,15 if text else 10,args["panel_per_class"],lengths,
                               seed*100+t,save=t<9)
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
    assert cfg["frozen"] and cfg["tasks"]==10 and cfg["keys"]=="class centroid"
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
