"""Training-only paired transfer test. Log identifiers and run times only."""
from pathlib import Path
import sys
import os
import json
import gc
import torch

OUT=Path.cwd()
sys.path.insert(0,str(OUT.parent))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from response_control import Window
from response_optimizer.cifar import record,now,strict,metrics
from response_optimizer.portfolio import build
from response_optimizer.engine import train
from language import Language
from vision import ImagesStream


def trial(task,setting,seed,order,arm,path,cfg):
    args=cfg[setting]
    task.reset(order,seed)
    if arm in cfg["anchors"]:
        assert setting=="vision"
        train(task.seq,seed,arm,path,factory=lambda a,m,p:build(task.seq,a,m,p),transports=("within",))
        return
    ctrl=Window(task.writable,capacity=cfg["capacity"],mode=arm) if arm!="base" else None
    stages,matrices=[],{}
    for t in range(cfg["tasks"]):
        torch.cuda.reset_peak_memory_stats()
        begin=now()
        task.start(t)
        logs=[]
        cost=steps=0
        audit={}
        extra=0.
        earlier=0
        for ep in range(args["epochs"]):
            if ctrl:
                start=now()
                ctrl.begin()
                cost+=now()-start
            steps+=task.epoch(ep)
            if ctrl:
                if arm=="robust" and t and ep==args["epochs"]-1:
                    # A blind branch. No statistic returned here is an input to the optimizer.
                    earlier=torch.cuda.max_memory_allocated()
                    separate=now()
                    with torch.random.fork_rng(devices=[0]):
                        audit["proposal"]=task.counterfactual()
                    extra=now()-separate
                    torch.cuda.reset_peak_memory_stats()
                start=now()
                with strict():
                    logs.append(ctrl.commit(task.observe))
                cost+=now()-start
        assert steps==args["steps"]
        memory={}
        if ctrl and t+1<cfg["tasks"]:
            start=now()
            with strict():
                memory=ctrl.remember(task.observe)
            assert memory["stored"]
            cost+=now()-start
        if setting=="vision":
            task.read()
        seconds=now()-begin-extra
        peak=max(earlier,torch.cuda.max_memory_allocated())
        begin=now()
        for key,row in task.evaluate().items():
            matrices.setdefault(key,[]).append(row)
        if audit:
            audit["accepted"]=task.counterfactual() if setting=="vision" else matrices["raw"][-1]
        stages.append(dict(train=seconds,peak=peak,control=cost,checks=logs,remember=memory,
                           retained=ctrl.memory_bytes if ctrl else 0,evaluate=now()-begin+extra,
                           audit=audit))
        record(path.name,dict(arm=arm,seed=seed,order=order,setting=setting,split="development",
                              classes=task.classes.tolist(),steps=steps,train_per_task=args["train"],
                              eval_per_task=args["dev"],trainable=args["trainable"],
                              stages=stages,matrices=matrices,
                              endpoints={k:metrics(m) for k,m in matrices.items()}))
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
    assert cfg["frozen"] and cfg["tasks"]==10
    import transformers
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   transformers=transformers.__version__,
                                   gpu=torch.cuda.get_device_properties(0).name))
    for setting in ("language","vision"):
        task=Language(OUT.parent/"resources_v104",cfg[setting]) if setting=="language" else ImagesStream(cfg[setting])
        arms=cfg["arms"]+(cfg["anchors"] if setting=="vision" else [])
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
