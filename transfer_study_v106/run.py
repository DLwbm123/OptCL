"""Task-start versus candidate responses. No development score is returned to a controller."""
from pathlib import Path
import json
import os
import gc
import sys
import torch

OUT = Path.cwd()
sys.path[:0] = [str(OUT.parent),str(OUT.parent/"transfer_study_v104")]
from transfer_study_v104.run import ImagesStream, Language, trial as reference
from response_optimizer.cifar import record, now, strict, metrics
from response_control.actions import Control


def trial(task,setting,seed,order,arm,path,cfg):
    if arm in ("base","robust") or arm in cfg["anchors"]:
        reference(task,setting,seed,order,arm,path,cfg)
        return
    args = cfg[setting]
    task.reset(order,seed)
    text = setting=="language"
    layers = task.blocks if text else [m for m in task.model.modules() if isinstance(m,torch.nn.Conv2d)]
    assert len(layers)==(16 if text else 20)
    ctrl = Control(layers,arm,cfg["spectrum"])
    stages,matrices = [],{}
    for t in range(10):
        torch.cuda.reset_peak_memory_stats()
        begin = now()
        task.start(t)
        extra = 0.
        earlier = steps = 0
        logs,audit = [],{}
        start = now()
        lengths = task.lengths[torch.as_tensor(task.panel_ids,device=task.device)] if text else None
        ctrl.begin(task.observe,lengths)
        control = now()-start
        for ep in range(args["epochs"]):
            steps += task.epoch(ep)
            if arm=="balanced" and t and ep==args["epochs"]-1:
                earlier = torch.cuda.max_memory_allocated()
                separate = now()
                with torch.random.fork_rng(devices=[0]):
                    audit["proposal"] = task.counterfactual()
                extra = now()-separate
                torch.cuda.reset_peak_memory_stats()
            start = now()
            with strict():
                info = ctrl.commit()
            if info:
                logs.append(info)
            control += now()-start
        assert steps==args["steps"]
        start = now()
        ctrl.finish(task.observe,lengths,remember=t<9)
        control += now()-start
        if not text:
            task.read()
        train = now()-begin-extra
        peak = max(earlier,torch.cuda.max_memory_allocated())
        start = now()
        for name,row in task.evaluate().items():
            matrices.setdefault(name,[]).append(row)
        if audit:
            audit["accepted"] = matrices["raw"][-1] if text else task.counterfactual()
        stages.append(dict(train=train,control=control,checks=logs,retained=ctrl.retained,
                           peak=peak,evaluate=now()-start+extra,audit=audit))
        record(path.name,dict(arm=arm,seed=seed,order=order,setting=setting,split="development",
                              classes=task.classes.tolist(),steps=steps,train_per_task=args["train"],
                              eval_per_task=args["dev"],trainable=args["trainable"],stages=stages,
                              matrices=matrices,endpoints={k:metrics(v) for k,v in matrices.items()}))
        print("progress",seed,setting+"-"+arm,t+1,round(train,2),flush=True)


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
    assert all(cfg[k]==original[k] for k in ("tasks","vision","language","capacity","metric"))
    assert cfg["frozen"] and cfg["tasks"]==10 and cfg["spectrum"]==8
    import transformers
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   transformers=transformers.__version__,gpu=torch.cuda.get_device_properties(0).name))
    for setting in ("language","vision"):
        lang = setting=="language"
        task=Language(OUT.parent/"resources_v104",cfg[setting]) if lang else ImagesStream(cfg[setting])
        arms=cfg["arms"]+(cfg["rank_control"] if lang else cfg["anchors"])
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
