"""External optimizer adapters in the same full-parameter trainer as v379/380."""
import copy
import os
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.flow import train, Instrument
from matrix_reference_v383.records import validate, verify, out
from matrix_reference_v383.sequence import Spin


class External(Instrument):
    def create(self,model,run):
        arm=run.rule
        lr=run.cfg.lr
        if arm=="spin":
            run.profile="stability"
            return Spin(model,lr,**run.settings["spin"])
        if arm=="stable":
            from solver import STABLE
            run.profile="auto"
            return STABLE(model.parameters(),lr=lr,**run.settings["stable"])
        assert arm=="muon"
        run.profile="upstream"
        cfg=copy.copy(run.cfg)
        cfg.optimizer="muon"
        return run.process(model,cfg,saved_codebooks=None,task_id=0)

    def begin(self,stage):
        if self.run.rule=="stable":
            assert self.core.task_index==stage-1
            self.core.start_task()
            assert self.core.task_index==stage
        if self.run.rule=="muon":
            assert [g["use_muon"] for g in self.param_groups]==[True,False]
            expected={id(p) for p in self.model.backbone.parameters() if p.ndim>=2}
            assert expected==set(map(id,self.param_groups[0]["params"]))

    def observe(self,end):
        a=self.run.rule
        c=self.core
        p=self.param_groups
        state=[c.state]
        observations={}
        if a=="muon":
            assert all("momentum_buffer" in c.state[x] for x in p[0]["params"])
            timed=p[1]["params"]
            observations.update(matrices=len(p[0]["params"]),aux=len(timed),
                                momentum=p[0]["momentum"],betas=list(p[1]["betas"]))
        else:
            timed=self.ps
        assert all(int(c.state[x]["step"])==end for x in timed)
        if a=="stable":
            group,=p
            assert all("anchor" in c.state[x] for x in self.ps)
            observations.update(task_index=c.task_index,calibration=bool(group["calibrating"]),
                                calibration_steps=group["calibration_steps"],
                                violation_memory=group["violation_memory"],**c.drift_stats()[0])
        if a=="spin":
            assert not c.active and c.fit==c.steps==end and c.evaluated>0
            assert all(torch.equal(x,y) for x,y in zip(self.ps,c.slow))
            state.extend([c.fast,c.slow])
            observations.update(training_forwards=c.fit,eval_forwards=c.evaluated)
        return dict(history=self.run.byte_count(state),**observations)


if __name__=="__main__":
    i=int(os.environ["ROW"])
    if i==0:
        from matrix_reference_v383.sequence import verify_sequence
        torch.cuda.set_per_process_memory_fraction(.1)
        verify_sequence()
        print("sequence check passed",flush=True)
    train(validate(),i,out,verify,External)
