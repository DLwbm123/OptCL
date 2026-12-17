import json
import torch
from trial import loop,setup,here

plan = json.loads((here/"plan.json").read_text())
prior = json.loads((here.parent/"class_transfer_pair_v221"/"plan.json").read_text())
allow = {"start","seconds","queue","baseline","standard","development_only","transforms","usage"}
assert all(v==prior[k] for k,v in plan.items() if k not in allow)
setup(loop, plan, here.parent/"visual_benchmark_v170")
job = plan["jobs"][0]
track = loop.Run(job,"reference")
cfg,task,runner = loop.init(job,track.logger())
torch.manual_seed(job[3])
task.np.random.seed(job[3])
ds = runner.TASKS[cfg.task](benchmark=cfg.benchmark,seed=cfg.seed,pc_valid=cfg.pc_valid)
split = loop.describe(ds,job)
prior_check = json.loads((here.parent/"class_transfer_pair_v221"/"checks.json").read_text())
assert split==prior_check["split"]
first,held = ds._train_datasets[0],ds._task_test_datasets[0]
train = [first[0][0] for _ in range(8)]
test = [held[0][0] for _ in range(8)]
assert any(not torch.equal(x,train[0]) for x in train[1:])
assert all(torch.equal(x,test[0]) for x in test[1:])
result = dict(flag=cfg.no_aug,train_transform=plan["transforms"],
              identical_indices_and_order=True,train_changes=True,heldout_fixed=True)
(here/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
