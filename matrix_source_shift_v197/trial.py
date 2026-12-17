"""Evaluate two label-free population directions in paired ten-stage runs."""
import contextlib
from pathlib import Path
import json
import os
import sys
import time
import torch
from shift import Matrix,root,loop,original

here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"matrix_channel_path_v186"))
from channel_path import Study
from development import setup
sys.path.insert(0,str(root/"matrix_transfer_gap_v196"))
from readout import probe,cosine


@torch.no_grad()
def read_only(study,stage):
    model=study.model
    saved=[(m,m.training) for m in model.modules()]
    group=torch.zeros(100,dtype=torch.bool)
    group[study.info["sequence"][stage-1]]=True
    layer=[m for m in model.modules() if isinstance(m,torch.nn.Linear)][-1]
    bank=study.replay.buffer._data
    assert len(bank)==500 and study.opt.probe.shape==layer.weight.shape
    bx,by,targets=[torch.stack(v) for v in zip(*bank,strict=True)]
    items=[z for source in study.task._task_test_datasets[:stage] for z in source]
    hx=torch.stack([z[0] for z in items])
    hy=torch.tensor([int(z[1]) for z in items])
    scores,gradients={},{}
    try:
        model.eval()
        for name,x,y,old in [("buffer",bx,by,targets),("heldout",hx,hy,None)]:
            features=[]
            def save(module,args,result):
                features.append(args[0].cpu())
            hook=layer.register_forward_hook(save)
            try:
                z=torch.cat([model(t.to(layer.weight.device)).cpu() for t in x.split(256)])
            finally:
                hook.remove()
            scores[name],gradients[name]=probe(z,torch.cat(features),y,group,old)
        risk=study.opt.probe.double().cpu()
        truth=gradients["heldout"]["hard"]
        replay=gradients["buffer"]["replay"]
        return dict(scores=scores,risk=cosine(risk,truth),replay=cosine(replay,truth),
                    average_norm=float(risk.norm()/study.batches))
    finally:
        for m,flag in saved:
            m.training=flag


class Trace(Study):
    def log(self,record,**kw):
        i=len(self.stages)
        active=f"task_summary/task_{i}/time_s" in record
        super().log(record,**kw)
        if active and i+1 in self.plan["audit"]:
            start=time.monotonic()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                self.stages[-1]["readout"]=read_only(self,i+1)
            self.stages[-1]["probe_s"]=time.monotonic()-start
            self.opt.probe=None
            self.opt.signals.probe=None


def run():
    plan=json.loads((here/"plan.json").read_text())
    i=int(os.environ["ROW"])
    job,rule=plan["jobs"][i],plan["rules"][i]
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert plan["frozen"] and job[0]==3 and plan["target"]==.0002 and rule in ("online","stored")
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Matrix
        setup(loop,plan,original)
        study=Trace(job,rule)
        study.plan=plan
        init=loop.init
        def prepare(job,logger):
            cfg,module,runner=init(job,logger)
            factory=runner.DERPlusPlus
            def make(*args,**kwargs):
                study.replay=factory(*args,**kwargs)
                return study.replay
            runner.DERPlusPlus=make
            return cfg,module,runner
        loop.init=prepare
        result=study.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
