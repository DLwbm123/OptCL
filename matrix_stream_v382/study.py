"""Online-only ablation of the pinned implementation, not an official result."""
import copy
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.records import out, validate, verify
from matrix_stream_v382.flow import train, Instrument


class Online(Instrument):
    def create(self,model,run):
        from fogo_config import get_fogo_config
        cfg=copy.copy(run.cfg)
        cfg.optimizer="fogo"
        # The upstream profile depends only on whether the first domain is sketch.
        first=run.info["sequence"][0]
        profile=get_fogo_config([first],has_reg=False,has_replay=False)
        run.profile="sketch_first" if first=="sketch" else "default"
        cfg.fogo={**cfg.fogo,**profile}
        assert not cfg.fogo.get("replay_enable",False)
        core=run.process(model,cfg,saved_codebooks=None,task_id=0)
        assert core._fogo_head is not None
        return core

    def clocks(self):
        c=self.core
        adam=c._adam
        steps={int(adam.state[x]["step"]) for g in adam.param_groups for x in g["params"]} if adam.state else {0}
        assert len(steps)==1
        return [c._fogo_backbone._step_count,c._fogo_head._step_count,steps.pop()]

    def begin(self,stage):
        assert self.clocks()==[self.start]*3
        assert [g["lr"] for g in self.param_groups]==[.00005,.00005,.000005]

    def observe(self,end):
        c=self.core
        optimizers=[c._fogo_backbone,c._fogo_head]
        books=[v for z in optimizers for v in z._codebooks.values()]
        assert all(z._codebooks for z in optimizers)
        data=[c._adam.state]+[(z.state,z._codebooks,z._projections) for z in optimizers]
        return dict(clocks=self.clocks(),task_ids=[z._task_counter for z in optimizers],
                    active=len(books),frozen=sum(len(v.frozen_bank) for v in books),
                    snapshot=sum(v.c_start is not None for v in books),
                    history=self.run.byte_count(data))


if __name__=="__main__":
    train(validate(),int(os.environ["ROW"]),out,verify,Online)
