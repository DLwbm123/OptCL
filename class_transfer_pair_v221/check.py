import json
from pathlib import Path
import torch
from trial import here, loop, setup, measure

plan = json.loads((here/"plan.json").read_text())
job = plan["jobs"][0]
setup(loop,plan,here.parent/"visual_benchmark_v170")
track = loop.Run(job,"reference")
cfg,task,runner = loop.init(job,track.logger())
ds = runner.TASKS[cfg.task](benchmark=cfg.benchmark,seed=cfg.seed,pc_valid=cfg.pc_valid)
sizes = loop.describe(ds,job)
assert len(ds.set_level(0,cfg.batch_size))==36
model = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3072,100))
row = measure(ds,model,0)[0]
assert row["hits"]/500==ds.test_task(model,"cpu")
assert row["within"]/500==ds.test_task_il(model,"cpu")
result = dict(split=sizes, replay=plan["derpp"], learning_rate=cfg.lr, clip=cfg.clip_grad_norm,
              transfer={k:cfg.fogo[k] for k in plan["transfer"]}, batches=36,
              dimensions=[cfg.fogo[k] for k in ("head_codebook_size","head_proj_dim","head_K_frz")],
              evaluator_matches_both=True)
(here/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
