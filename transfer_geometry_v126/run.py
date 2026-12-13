"""Language-only intervention on the two orthogonal components. All data stay in the training split."""
from pathlib import Path
import sys
import json
import os
import torch
from components import Component,measure
OUT=Path.cwd()
sys.path[:0]=[str(OUT.parent),str(OUT.parent/"transfer_study_v104")]
from response_control.step_budget import Controller,precise,flatten
from response_optimizer.cifar import record
import transfer_study_v116.run as parent


class Diagnostic(Controller):
    def __init__(self,layers,mode):
        self.variant=mode
        super().__init__(layers,"random" if mode=="sham" else "joint")

    def start(self,opt,interval):
        super().start(opt,interval)
        if self.tasks:
            with precise():
                step=self.proposal
                step.maps=[Component(op,self.variant) for op in step.maps]
                self.motion=torch.zeros_like(step.entry,dtype=torch.float64)

    @torch.no_grad()
    def after(self,*args):
        step=self.proposal
        proposal=flatten(step.params)
        self.motion.add_(proposal.double()-step.prior.double())
        super().after(*args)
        if self.count%self.interval==0:
            with precise():
                actual=flatten(step.params)-step.entry
                extra=measure(step.maps,actual,self.motion.float(),proposal-step.entry)
                self.checks[-1].update(extra)


def main():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    original=json.loads((OUT.parent/"transfer_study_v116"/"lock.json").read_text())
    assert cfg["frozen"] and cfg["study"]=="language" and cfg["parent"]==116
    assert all(cfg[k]==original[k] for k in ("language","tasks","pairs","keys","metric"))
    import transformers
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                   transformers=transformers.__version__,gpu=torch.cuda.get_device_properties(0).name))
    model=parent.Language(OUT.parent/"resources_v104",cfg["language"])
    arms=cfg["arms"]
    normal=parent.Controller
    parent.Controller=Diagnostic
    try:
        for i,(order,seed) in enumerate(cfg["pairs"]):
            for arm in arms[i:]+arms[:i]:
                path=OUT/f"language-{seed}-{arm}.json"
                if path.exists():
                    r=json.loads(path.read_text())
                    assert (order,seed,arm,"development")==(
                        r["order"],r["seed"],r["arm"],r["split"])
                    if len(r["stages"])==10:
                        continue
                parent.trial(model,"language",seed,order,arm,path,cfg)
    finally:
        parent.Controller=normal


if __name__=="__main__":
    main()
