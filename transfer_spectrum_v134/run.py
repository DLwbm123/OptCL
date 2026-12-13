"""Fixed training, read-only snapshots and terminal interventions; no test split."""
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
import gc
import os
import io
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import transformers

root = Path.cwd().parent
sys.path.insert(0, str(root))
from response_optimizer.cifar import now, record, strict, epoch, expand, score
from response_optimizer.upstream import load
from transfer_pilot_v130.classification import Text, Vision
from measure import snapshot, measure, interventions
import external


class ImageStep:
    """Keep v36 current-row views and map DeiT's token tensors to the auxiliary group."""
    def __init__(self, model, kind, arm, group, books, reference):
        self.aliases = []
        self.model = model
        if kind == "transformer":
            view = nn.Module()
            for key in ["conv1", "layer1", "layer2", "layer3", "layer4"]:
                view.add_module(key, nn.ParameterList())
            for name, p in model.trunk.named_parameters():
                if p.ndim == 3:
                    q = nn.Parameter(p.detach().view(-1))
                    self.aliases.append((p, q))
                    view.conv1.append(q)
                elif "encoder_layer_" in name:
                    number = int(name.split("encoder_layer_")[1].split(".")[0])
                    getattr(view, "layer"+str(1+number//3)).append(p)
                else:
                    view.conv1.append(p)
            view.fc = model.fc
            assert len(self.aliases) == 2
        else:
            view = model
        self.inner = reference(view, group, arm, books)
        self.param_groups = self.inner.opt.param_groups

    def zero_grad(self, **kwargs):
        self.inner.zero_grad()
        for p, _ in self.aliases:
            p.grad = None

    def step(self):
        for p, q in self.aliases:
            assert p.grad is not None
            q.grad = p.grad.reshape(-1)
        self.inner.step()


def language_step(task, arm, rates, g, books):
    from interventions.muon import SingleDeviceMuonWithAuxAdam
    if arm == "adam":
        assert task.opt.param_groups[0]["lr"] == rates["adam"]
        return task.opt
    if arm == "muon":
        return SingleDeviceMuonWithAuxAdam([dict(params=list(task.writable),
            use_muon=True, lr=rates[arm])])
    opt = external.get_fogo_optimizer_for_llava(task.model, lr=rates[arm],
        min_fogo_dim=8, n_lm_layers=len(task.model.model.layers), K_frz=23,
        task_id=g, codebook_state_dict=books, print_routing=False)
    opt.set_task(g)
    opt.begin_task_snapshot()
    assert all(opt._use_fogo(p, opt.param_groups[0]) for p in task.writable)
    return opt


@torch.no_grad()
@strict()
def evaluate(task, g, text):
    # All measurement endpoints share the same TF32 policy, including LoRA products.
    if text:
        return [{k:r[k] for k in ("seen","within","nll")}
                for r in task.evaluate()["raw"]]
    _, z, y = task.seq.evaluate(task.model, g)
    rows = score(z,y)
    for row, a, b in zip(rows, z.chunk(g+1), y.chunk(g+1)):
        row["nll"] = float(F.cross_entropy(a,b))
    return rows


class Observe:
    def __init__(self, opt, count, ps, blocks, evaluate, cfg):
        self.opt = opt
        self.count = count
        self.ps = ps
        self.blocks = blocks
        self.eval = evaluate
        self.start = snapshot(ps)
        self.frames = {max(3,round(f*count/100)):f for f in cfg["frames"]}
        assert len(self.frames)==len(cfg["frames"]) and min(self.frames)>=3
        self.records = []
        self.i = 0

    def zero_grad(self, **kwargs):
        self.opt.zero_grad(**kwargs)

    def step(self):
        self.i += 1
        if self.i+1 in self.frames:
            self.older = snapshot(self.ps)
        if self.i in self.frames:
            prev = snapshot(self.ps)
        self.opt.step()
        if self.i in self.frames:
            with strict():
                layers, effective = measure(self.ps, self.start, prev, self.older, self.blocks)
            self.records.append(dict(index=self.i, pct=self.frames[self.i], layers=layers,
                                effective=effective, scores=self.eval()))


def train_pair(cfg, kind, arm, seed, order, index, reference):
    prev = json.loads((root/"transfer_pilot_v130"/"lock.json").read_text())
    prev.update(seed=seed, order=order)
    text = kind == "language"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = now()
    task = Text(prev).task if text else Vision(prev,kind)
    options = prev["language" if text else "vision"]
    steps = options["steps"]
    if text:
        blocks = task.blocks
        ps = [p for b in blocks for p in (b.a,b.b)]
        assert set(ps)==set(task.writable)
    else:
        blocks = []
        ps = [p for name,p in task.model.named_parameters()
              if not name.startswith("fc.") and p.ndim in (2,4)]
    assert len(ps) == dict(cnn=20,transformer=49,language=32)[kind]
    shape = [list(p.shape) for p in ps]
    initial_norm = [float(p.detach().norm()) for p in ps]
    books, book_sizes, rates = None, [], []
    for g in range(2):
        with redirect_stdout(io.StringIO()):
            if text:
                task.start(g)
                opt = language_step(task,arm,cfg["lr"]["text"],g,books)
            else:
                m = task.model
                old = [p.detach().clone() for p in m.fc.parameters()]
                expand(m,10*g,seed)
                if arm == "adam":
                    opt = torch.optim.Adam(m.parameters(),lr=options["lr"])
                else:
                    opt = ImageStep(m,kind,arm,g,books,reference)
            rates.append([float(pg["lr"]) for pg in opt.param_groups])
            def read():
                if text:
                    return evaluate(task, g, True)
                flags = [(layer,layer.training) for layer in m.modules()]
                try:
                    return evaluate(task, g, False)
                finally:
                    for layer, flag in flags:
                        layer.training = flag
            if g:
                monitor = Observe(opt,steps,ps,blocks,read,cfg)
            use = monitor if g else opt
            if text:
                task.opt = use
                taken = sum(task.epoch(ep) for ep in range(options["epochs"]))
            else:
                taken = 0
                for ep in range(options["epochs"]):
                    epoch(m,use,task.seq,g,seed,ep)
                    taken += task.seq.steps  # epoch verifies the batch count internally
                if g:
                    assert all(torch.equal(p[:10],v) for p,v in zip(m.fc.parameters(),old))
            assert taken == steps
            if arm == "fogo":
                from adapter import bytes_of
                if text:
                    assert all("B" in opt.state[p] and "B_fast" in opt.state[p] for p in ps)
                    opt.freeze_task_centroids()
                    books = opt.codebook_state_dict()
                    assert sum(len(s.frozen_bank) for s in books["codebooks"].values())>0
                else:
                    books = opt.inner.end(expected_steps=steps)
                book_sizes.append(bytes_of(books))
            elif arm == "muon":
                inner = opt if text else opt.inner.opt
                assert all("momentum_buffer" in inner.state[p] for p in ps)
        if not g:
            baseline = read()[0]
            print("stage", index, 1, round(now()-t0,2), flush=True)
    assert monitor.i == steps and len(monitor.records)==len(cfg["frames"])
    assert monitor.records[-1]["scores"] == read()
    with strict():
        actions = interventions(ps,monitor.start,blocks,cfg["alpha"],read)
    assert monitor.records[-1]["scores"] == read()
    return dict(index=index, seed=seed, order=order, setting=kind, arm=arm, split="development",
                steps=steps, initial=baseline, rates=rates, shape=shape, norms=initial_norm,
                books=book_sizes, frames=monitor.records, actions=actions,
                seconds=now()-t0, peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    cfg=json.loads(Path("lock.json").read_text())
    assert cfg["frozen"] and cfg["split"]=="development"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.mha.set_fastpath_enabled(False)
    reference=load(deterministic=True)
    lane=int(os.environ.get("AHEAD",0))
    partitions={1:(17,18),2:(14,15,16),3:(10,11,12,13),4:(9,18)}
    if lane==4:
        assert Path("pair-07.json").exists() and Path("ahead-1.txt").read_text().strip()=="0"
    if not lane:
        record("environment.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_properties(0).name, transformers=transformers.__version__))
    jobs=[(kind,arm,seed,order) for order,seed in cfg["pairs"]
          for arm in cfg["arms"] for kind in cfg["settings"]]
    for i,job in enumerate(jobs,1):
        if lane and i not in partitions[lane]:
            continue
        if lane and Path("pair-08.json" if lane==4 else "pair-07.json").exists():
            break
        f=f"pair-{i:02d}.json"
        if Path(f).exists():
            r=json.loads(Path(f).read_text())
            assert job==(r["setting"],r["arm"],r["seed"],r["order"])
            continue
        r=train_pair(cfg,*job,i,reference)
        if lane:
            record(f"ahead-{i}.json",r)
            if Path("pair-08.json").exists():
                break
            os.link(f"ahead-{i}.json",f)
        else:
            record(f,r)
        print("stage",i,2,round(r["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
