"""CIFAR-100 Class-IL. Test one transferred recipe on training-file holdouts only."""
from pathlib import Path
import json
import sys
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"hundred_development_v181"))
import development
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from shared import execute, loop


def recipe(cfg, plan):
    assert cfg.n_epochs == plan["epochs"] == 50 and cfg.batch_size == 128
    assert cfg.lr == .005 and cfg.clip_grad_norm == 0. and cfg.no_aug and not cfg.task_il_train
    assert not cfg.gpm_schedule and not cfg.freeze_norm and cfg.pc_valid == 0
    f = cfg.fogo
    assert cfg.der_plus_plus["enable"]
    assert all(cfg.der_plus_plus[k] == v for k,v in plan["derpp"].items())
    expected = dict(head_lr=.001, adam_lr=.001, ns_steps_slow=1, ns_steps_fast=2,
                    xi=.1, gamma_st_min=.1, gamma_st_max=.2, gamma_lt=.8,
                    gamma_lt_pos=.8, lt_target_radius=.8, reset_every=100,
                    update_scale=.2, head_update_scale=.1)
    assert expected.keys()==plan["transfer"].keys() and all(f[k]==v for k,v in expected.items())
    cfg.lr, cfg.clip_grad_norm = plan["learning_rate"], plan["clip"]
    f.update(plan["transfer"])
    fixed = dict(head_codebook_size=100, head_proj_dim=128, head_K_frz=40, head_epsilon_st=.0884,
                 max_active_frozen=96, K_frz=400, n_tasks_total=10, frozen_budget_ratio=.45)
    assert all(f[k]==v for k,v in fixed.items())
    return dict(clip=cfg.clip_grad_norm, derpp=plan["derpp"], reference_lr=cfg.lr,
                reference_transfer=plan["transfer"], retained=fixed)


@torch.no_grad()
def measure(ds, model, stage):
    """Only evaluator statistics. No forward metadata is passed to the optimizer."""
    prev = model.training
    model.eval()
    device = next(model.parameters()).device
    owner = torch.empty(100,dtype=torch.long,device=device)
    classes = torch.as_tensor(ds._task_schedule, device=device)
    assert classes.shape == (10,10)
    owner[classes] = torch.arange(10,device=device)[:,None]
    rows = []
    for j,subset in enumerate(ds._task_test_datasets[:stage+1]):
        data = subset.dataset
        ids = torch.as_tensor(subset.indices,dtype=torch.long)
        x = data.saved[ids]
        y = torch.tensor(data.targets,dtype=torch.long)[ids].to(device)
        assert len(y)==500 and (owner[y]==j).all()
        logits = torch.cat([model(part.to(device)) for part in x.split(256)])
        assert logits.shape==(len(y),100) and torch.isfinite(logits).all()
        pred = logits.argmax(1)
        win = owner[pred]
        hit = pred==y
        col = classes[j].sort().values
        inside = col[logits[:,col].argmax(1)]==y
        lost = inside & ~hit
        assert (inside | ~hit).all() and not (lost & (win==j)).any()
        buckets = torch.bincount(win[lost],minlength=10).tolist()
        rows.append(dict(task=j+1,n=len(y),hits=int(hit.sum()),within=int(inside.sum()),
                         lost_to=buckets,cross=sum(buckets),current=buckets[stage],
                         old=sum(buckets[:stage]),future=sum(buckets[stage+1:]),
                         predicted=torch.bincount(win,minlength=10).tolist()))
    model.train(prev)
    return rows


class Study(loop.Run):
    def log(self,record,**kw):
        i = len(self.stages)
        prefix = f"task_summary/task_{i}/"
        if prefix+"time_s" not in record:
            return super().log(record,**kw)
        assert self.calls==1800 and self.batches==36
        with torch.random.fork_rng(devices=[0]):
            grid = measure(self.task, self.model, i)
        super().log(record,**kw)
        row = self.stages[-1]
        assert all(abs(z["hits"]/z["n"]-acc)<1e-6 for z,acc in zip(grid,row["all"],strict=True))
        for j,g in enumerate(grid):
            assert abs(g["within"]/g["n"]-record[prefix+f"til_acc_on_t{j}"])<1e-6
        row["grid"] = grid

    def run(self):
        result = super().run()
        result["recipe"] = dict(clip=self.plan["clip"], derpp=self.plan["derpp"],
                                reference_lr=self.plan["learning_rate"] if not self.job[-1] else None,
                                transfer=self.plan["transfer"] if not self.job[-1] else None)
        if not self.job[-1]:
            assert all(s["rates"]==[.002,.0005,.0005] for s in self.stages)
        return result


def setup(training,plan,original):
    prior = json.loads((here.parent/"hundred_development_v181"/"plan.json").read_text())
    assert all(prior[k]==plan[k] for k in ("partition","heldout","source","target","rate"))
    development.setup(training,plan,original)
    init = training.init
    def create(job,logger):
        cfg,task,runner = init(job,logger)
        recipe(cfg,plan)
        return cfg,task,runner
    training.init,training.Run = create,Study


if __name__=="__main__":
    execute(here,setup)
