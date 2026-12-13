"""Two-task training. Fix every probe and prediction before opening development data."""
from pathlib import Path
import gc
import json
import sys
import numpy as np
import torch
import transformers
from torch.nn import functional as F
from torch.optim.optimizer import register_optimizer_step_pre_hook

root = Path.cwd().parent
sys.path.insert(0, str(root))
from response_optimizer.cifar import now, record, strict
from transfer_pilot_v130.control import pack, write
from transfer_pilot_v130.classification import Vision, Text
from risk import controls, fit, prepare, predict, nbytes, risk
from quadratic import simulate


def training_panel(task):
    if isinstance(task, Vision):
        # Four examples per class, grouped as four balanced panels.
        ids = task.panels[0].reshape(10, 4).T.contiguous()
        def loss(idx):
            x, y = next(task.seq.train.batches(idx))
            return F.cross_entropy(task.model(x).float(), task.seq.lut[y])
    else:
        ids = task.ids
        loss = task.task.loss
    return ids, loss


def grad(loss, params):
    return pack(torch.autograd.grad(loss, params))


def bank(task, params):
    ids, loss = training_panel(task)
    size = sum(p.numel() for p in params)
    rows = torch.empty(sum(map(len, ids)), size, device="cuda")
    i = 0
    for group in ids:
        for j in range(len(group)):
            rows[i].copy_(grad(loss(group[j:j+1]), params))
            i += 1
    assert i == len(rows) and torch.isfinite(rows).all()
    return rows


def directions(task, params, d, recent):
    ids, loss = training_panel(task)
    pieces = [-grad(loss(group), params) for group in ids]
    vecs = pieces + [torch.stack(pieces).mean(0), recent, d]
    assert all(torch.isfinite(v).all() and v.norm() > 0 for v in vecs)
    return [v * (d.norm() / v.norm()) for v in vecs]


def evaluate_old(task, params, backward=False):
    count, total, inside = 0, 0., 0.
    slope = torch.zeros_like(pack(params)) if backward else None
    with torch.set_grad_enabled(backward):
        if isinstance(task, Vision):
            for x, y in task.seq.train.batches(task.seq.valid[0]):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = task.model(x).float()
                target = task.seq.lut[y]
                loss = F.cross_entropy(z, target)
                n = len(y)
                if backward:
                    slope.add_(grad(loss, params), alpha=n)
                total += n * float(loss.detach())
                inside += n * float(F.cross_entropy(z.detach()[:, :10], target))
                count += n
            assert count == 500
        else:
            ids = task.task.valid[0]
            for j in range(0, len(ids), 64):
                group = ids[j:j+64]
                loss = task.task.loss(group)
                if backward:
                    slope.add_(grad(loss, params), alpha=len(group))
                total += len(group) * float(loss.detach())
                count += len(group)
            assert count == 300
            inside = total
    return total/count, inside/count, slope/count if backward else None


def run_pair(cfg, kind, order, seed, idx):
    old = json.loads((root/"transfer_pilot_v130"/"lock.json").read_text())
    old.update(order=order, seed=seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = now()
    task = Text(old) if kind == "language" else Vision(old, kind)
    count = task.cfg["steps"] if kind != "language" else old[kind]["steps"]
    # Only coordinates persistent across tasks. No architectural partition in the estimator.
    params = tuple(task.shared) + tuple(task.comp)
    assert len(set(params)) == len(params)
    steps1 = task.train(0)
    assert steps1 == count
    t1 = now()
    origin = pack(params)
    with strict():
        rows = bank(task, params)
        sampled = now()
        states = fit(rows, cfg["rank"])
        assert torch.equal(origin, pack(params))
    built = now()
    print("stage", idx, 1, round(built-start, 2), flush=True)

    snapshots = []
    calls = 0
    def before_step(opt, args, kwargs):
        nonlocal calls
        if calls == count - cfg["window"]:
            snapshots.append(pack(params))
        calls += 1
    handle = register_optimizer_step_pre_hook(before_step)
    try:
        steps = task.train(1)
    finally:
        handle.remove()
    assert calls == steps == count and len(snapshots) == 1
    trained = now()
    x = pack(params)
    d = x - origin
    with strict():
        probes = directions(task, params, d, x - snapshots.pop())
        assert len(probes) == len(cfg["probes"])
        t = now()
        updated = prepare(states, d)
        transported = now() - t
        base = controls(rows, cfg["rank"], d)
        tests, timings = [], []
        for k, vec in enumerate(probes):
            for radius in cfg["radii"]:
                for sign in (-1, 1):
                    # Measure actual representable displacement.
                    step = (x + sign * radius * vec) - x
                    assert abs(float(step.norm()/d.norm()) / radius - 1) < .005
                    y = predict(base, states, updated, step)
                    timings.append(step)
                    tests.append(dict(probe=cfg["probes"][k], radius=radius, sign=sign,
                                      **{m:float(z) for m,z in y.items()}))
        t = now()
        checks = [risk(updated, step) for step in timings]
        elapsed = now() - t
        assert all(float(a) == r["dynamic"] and float(b) == r["guard"]
                   for (a,b), r in zip(checks, tests))
    dim = d.numel()
    memory = dict(parameters=dim, observations=len(rows), fp32_entry=origin.numel()*4,
                  guard=nbytes(states), diagonal=dim*8, lowrank=(1+cfg["rank"])*dim*4,
                  full=(1+len(rows))*dim*4)
    del rows, base, updated, states, checks, timings
    assert torch.equal(pack(params), x)
    # No choices below this point. Old development gradients are audit-only.
    initial, initial_restricted, oracle = evaluate_old(task, params, True)
    for r in tests:
        vec = probes[cfg["probes"].index(r["probe"])]
        point = x + r["sign"] * r["radius"] * vec
        r["local"] = float(oracle.dot(point-x))
        write(params, point)
        loss, restricted, _ = evaluate_old(task, params)
        r["truth"] = loss - initial
        r["inside"] = restricted - initial_restricted
    write(params, x)
    assert torch.equal(x, pack(params))
    assert evaluate_old(task, params)[:2] == (initial, initial_restricted)
    return dict(setting=kind, pair=idx, seed=seed, order=order, split="development",
                steps=[count, steps], memory=memory, drift=float(d.norm()),
                seconds=dict(total=now()-start, t1=t1-start, t2=trained-built,
                             collect=sampled-t1, fit=built-sampled,
                             transport=transported, predict_one=elapsed/len(tests)),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,
                anchor_loss=initial, anchor_inside=initial_restricted, tests=tests)


if __name__ == "__main__":
    cfg = json.loads(Path("lock.json").read_text())
    assert cfg["frozen"] and cfg["split"] == "development" and cfg["tasks"] == 2
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    record("environment.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_properties(0).name,
                                   transformers=transformers.__version__))
    if not Path("worlds.json").exists():
        record("worlds.json", simulate(cfg))
    print("control complete", flush=True)
    jobs = [(kind, order, seed) for order, seed in cfg["pairs"] for kind in cfg["settings"]]
    for i, job in enumerate(jobs, 1):
        f = f"pair-{i:02d}.json"
        if Path(f).exists():
            obj = json.loads(Path(f).read_text())
            assert (obj["setting"], obj["order"], obj["seed"]) == job
            continue
        obj = run_pair(cfg, *job, i)
        record(f, obj)
        print("stage", i, 2, round(obj["seconds"]["total"], 2), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
