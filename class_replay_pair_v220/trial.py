"""One development trajectory. DER++ remains outside the optimizer."""
from collections import Counter
from pathlib import Path
import json
import random
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"matrix_scale_v176"))
import dataset
sys.path.insert(0, str(here.parent/"matrix_retention_v171"))
import inputs
from diagnostic import use
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from shared import execute, loop


def recipe(cfg, plan):
    assert cfg.lr == .002 and cfg.clip_grad_norm == 2 and cfg.batch_size == 128
    assert cfg.n_epochs == plan["epochs"] == 20
    opt = cfg.der_plus_plus
    assert opt["enable"] and [opt[k] for k in ("buffer_size", "replay_batch_size", "alpha", "beta", "temperature")] == [200,16,.25,.25,2.]
    assert plan["derpp"] == dict(buffer_size=200, replay_batch_size=32, alpha=.1, beta=.5, temperature=2.)
    opt.update(plan["derpp"])
    assert cfg.fogo["ns_steps_slow"] == cfg.fogo["ns_steps_fast"] == 4


def separated(base, track):
    """Match v176's streams without its auxiliary gradient probes."""
    seed = track.job[3]
    main, extra = random.Random(seed), random.Random(seed+117893)
    class Replay(base):
        def __init__(self, **kw):
            super().__init__(**kw)
            assert (self.alpha,self.beta,self.temperature,self.replay_batch_size,self.buffer.capacity) == (.1,.5,2.,32,200)
            track.replay = self
            track.draws = 0

        def replay_loss(self, model, device):
            if track.calls == 1420:
                with use(extra):
                    return super().replay_loss(model, device)
            track.draws += 1
            with use(main):
                return super().replay_loss(model, device)

        def observe(self, inputs, labels, logits):
            with use(main):
                super().observe(inputs, labels, logits)
    return Replay


class Study(loop.Run):
    def run(self):
        original_setup = loop.init
        def make(job, logger):
            cfg, task, runner = original_setup(job, logger)
            runner.DERPlusPlus = separated(runner.DERPlusPlus, self)
            return cfg, task, runner
        loop.init = make
        row = super().run()
        row["recipe"] = self.plan["derpp"]
        return row

    def log(self, record, **kwargs):
        i = len(self.stages)
        if f"task_summary/task_{i}/time_s" not in record:
            return super().log(record, **kwargs)
        assert self.calls == 1420 and self.batches == 71 and self.draws == i*1420
        buf = self.replay.buffer
        assert len(buf) == 200 and buf._n_seen == 180000*(i+1)
        saved = Counter(int(y)//2 for _,y,_ in buf._data)
        grid = inputs.grid(self.task, self.model, i)
        super().log(record, **kwargs)
        row = self.stages[-1]
        assert all(abs(z["hits"]/z["n"]-acc)<1e-6 for z,acc in zip(grid,row["all"],strict=True))
        row.update(grid=grid, stored_groups=[saved[k] for k in range(5)], draws=self.draws)


def setup(training, plan, original):
    prior = json.loads((here.parent/"matrix_scale_v176"/"plan.json").read_text())
    assert all(prior[k]==plan[k] for k in ("partition","offset","train","heldout","epochs","source","target","rate"))
    init = training.init
    def create(job, logger):
        cfg, task, runner = init(job, logger)
        recipe(cfg, plan)
        task.datasets.CIFAR10 = dataset.split(original/"data"/"cifar-10-batches-py", plan)
        return cfg, task, runner
    training.init, training.describe, training.Run = create, inputs.describe, Study


if __name__ == "__main__":
    execute(here, setup)
