"""Check both implementations with identical gradients and profile a synthetic stream."""
import copy
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from matrix_domains_v245.study import source
from matrix_window_v363.timing import state_bytes
from matrix_probe_v364.optimizer import gram_error
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_portable_v376.check import audit


def gradient(net, pair):
    x, y = pair
    net.zero_grad(set_to_none=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(net(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)


def phase(tick):
    if tick % 20 == 0:
        return "merge"
    if tick % 5 == 0:
        return "correct"
    if (tick - 1) % 10 == 0:
        return "sample"
    return "ordinary"


def main():
    t = time.perf_counter()
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    kind = plan["jobs"][i]
    dest = here/"results"/f"run-{i}.json"
    assert __debug__ and plan["frozen"] and plan["version"] == 376
    assert os.environ["JOB"] == "run" and int(os.environ["DEVICE"]) == 4
    assert not dest.exists() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"], 0)
    uid = str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.chdir(source)
    sys.path.insert(0, str(source))
    from matrix_domain_transfer_v208.trial import model

    base = model(kind, plan["seed"]).train()
    assert base.fc.out_features == 7
    for m in base.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    torch.manual_seed(plan["seed"])
    pool = [(torch.randn(128, 3, 96, 96, device="cuda"),
             torch.randint(7, (128,), device="cuda")) for _ in range(20)]
    test = audit(copy.deepcopy(base), pool, gradient, plan["lr"])
    print("verified", i, test["parameter_error"], flush=True)
    runs = {}
    for arm, constructor in (("adam", torch.optim.Adam), ("portable", ResponseAdam)):
        net = copy.deepcopy(base)
        runs[arm] = net, constructor(net.parameters(), lr=plan["lr"])
    del base

    def window(arm, mode, steps):
        net, opt = runs[arm]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for j in range(steps):
            if mode == "full":
                gradient(net, pool[j % len(pool)])
            opt.step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000 / steps

    for arm in runs:
        torch.manual_seed(plan["seed"] + 1)
        window(arm, "full", 60)
    wall, events = [], []
    for mode in ("full", "isolated"):
        for b in range(10):
            for pos, arm in enumerate(list(runs)[::(-1)**b]):
                ms = window(arm, mode, 20)
                wall.append(dict(arm=arm, block=b, mode=mode, position=pos, ms=ms))
        print("finished", mode, flush=True)
    states = {arm: state_bytes(opt) for arm, (_, opt) in runs.items()}
    assert runs["portable"][1].param_groups[0]["tick"] == 460

    markers = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
    for marker in markers:
        marker.record()
    for b in range(10):
        for pos, arm in enumerate(list(runs)[::(-1)**b]):
            _, opt = runs[arm]
            torch.cuda.synchronize()
            markers[0].record()
            for j in range(20):
                opt.step()
                markers[j+1].record()
            torch.cuda.synchronize()
            for j in range(20):
                tick = 461 + 20*b + j
                events.append(dict(arm=arm, block=b, position=pos, tick=tick,
                                   phase=phase(tick), ms=markers[j].elapsed_time(markers[j+1])))
    for arm, (net, opt) in runs.items():
        assert torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all()
        assert all(int(opt.state[p]["step"]) == 660 for p in net.parameters())
    port = runs["portable"][1]
    err = gram_error(port)
    assert port.param_groups[0]["tick"] == 660 and err < .001
    assert all(r["ms"] > 0 for r in events + wall)
    result = dict(version=376, device=int(os.environ["DEVICE"]), row=i, job=kind,
                  steps=660, audit=test, gram=err, state_bytes=states, wall=wall,
                  events=events, elapsed=time.perf_counter()-t, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    tmp.replace(dest)
    print("row complete", i, flush=True)


if __name__ == "__main__":
    main()
