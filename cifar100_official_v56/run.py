"""Blind, fixed-manifest full train/test runs. Invoke only after protocol freeze."""
import json
import sys
from pathlib import Path
import torch

OUT = Path.cwd()
sys.path.insert(0,str(OUT.parent))
from response_optimizer.cifar import Images, Sequence, record
from response_optimizer.portfolio import execute
from response_optimizer.upstream import load


def run():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    manifest = json.loads((OUT/"lock.json").read_text())
    assert manifest["frozen"] is True
    assert manifest["train_per_class"]==500 and manifest["test_per_class"]==100
    assert manifest["epochs"]==15 and manifest["tasks"]==10
    assert not any((OUT/"data"/name).is_dir() for name in ("train","test"))
    reference = load(deterministic=True)
    dev = torch.cuda.get_device_properties(0)
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   cudnn=torch.backends.cudnn.version(),gpu=dev.name,
                                   batch=128,size=96,steps_per_task=600,epochs=15,
                                   deterministic_reference_update=True))
    training = Images("train")
    held_out = Images("test")
    i = 0
    for cohort,group in manifest["cohorts"].items():
        for order,seed in group["pairs"]:
            print("sequence",i+1,"of",sum(len(m["pairs"]) for m in manifest["cohorts"].values()),flush=True)
            seq = Sequence(training,order,held_out)
            execute(seq,seed,group["arms"],i,reference,group["transports"],trace_objective=True)
            i += 1


if __name__=="__main__":
    run()
