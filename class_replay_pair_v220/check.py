"""Verify the actual pinned replay loss and partition on CPU, without a training step."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from trial import loop, setup, separated, here

plan = json.loads((here/"plan.json").read_text())
job = plan["jobs"][0]
setup(loop, plan, here.parent/"visual_benchmark_v170")
track = loop.Run(job, "reference")
cfg, module, runner = loop.init(job, track.logger())
ds = runner.TASKS[cfg.task](benchmark=cfg.benchmark, seed=cfg.seed, task_order=cfg.task_order)
sizes = loop.describe(ds, job)
assert len(ds.set_level(0, cfg.batch_size)) == 71
replay = separated(runner.DERPlusPlus, track)(**plan["derpp"])
track.calls = 0
x = torch.arange(320).float().reshape(32,10)/100
y = torch.arange(32) % 10
replay.observe(x, y, 3*x)
actual = replay.replay_loss(torch.nn.Identity(), "cpu")
expected = .1*F.mse_loss(x, 1.5*x)+.5*F.cross_entropy(x,y)
assert torch.allclose(actual, expected) and track.draws == 1
track.calls = 1420
replay.replay_loss(torch.nn.Identity(), "cpu")
assert track.draws == 1
result = dict(split=sizes, replay=plan["derpp"], synthetic_loss=float(actual),
              expected=float(expected), separate_boundary_draw=True, batches=71)
(here/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
