"""Device-resident, synthetic 96 px seven-class compute test; no validation data."""
import copy
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from matrix_domains_v245.study import source

from matrix_probe_v364.optimizer import WindowStep, gram_error
ARMS = ("adam", "fresh1", "window")
if (here/"candidate.py").is_file():
    from candidate import EvidenceFast
    ARMS += ("external",)
SEED, WARM, PERIOD = 81431, 60, 20


def state_bytes(opt):
    """Unique optimizer tensor storage, including host scalar states."""
    seen = {}
    def visit(x):
        if isinstance(x, torch.Tensor):
            s = x.untyped_storage()
            seen[str(s.device), s.data_ptr()] = s.nbytes()
        elif isinstance(x, dict):
            for y in x.values():
                visit(y)
        elif isinstance(x, (list, tuple)):
            for y in x:
                visit(y)
    visit(opt.state)
    return sum(seen.values())


def main():
    dest = here / "results/timing.json"
    assert __debug__ and not dest.exists() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.1, 0)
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
    from matrix_window_v363.optimizer import build

    base = model("transformer", SEED).train()
    assert base.fc.out_features == 7
    torch.manual_seed(SEED)
    pool = [(torch.randn(128, 3, 96, 96, device="cuda"),
             torch.randint(7, (128,), device="cuda")) for _ in range(PERIOD)]
    runs = {}
    for arm in ARMS:
        net = copy.deepcopy(base)
        if arm == "adam":
            opt = torch.optim.Adam(net.parameters())
        elif arm == "fresh1":
            opt = build(net.parameters(),arm)
        elif arm == "window":
            opt = WindowStep(net.parameters())
        else:
            opt = EvidenceFast(net.parameters())
        runs[arm] = net, opt
    del base
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def window(arm, mode, steps):
        net, opt = runs[arm]
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        start.record()
        for j in range(steps):
            if mode == "full":
                x, y = pool[j % PERIOD]
                net.zero_grad(set_to_none=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            if arm != "fresh1":
                opt.step()
            else:
                opt.step(graph=True)
        end.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) * 1000 / steps
        gpu = start.elapsed_time(end) / steps
        assert wall > 0 and gpu > 0
        return dict(wall_ms=wall, cuda_ms=gpu,
                    extra_peak_bytes=torch.cuda.max_memory_allocated() - baseline)

    for i, arm in enumerate(ARMS):
        window(arm, "full", WARM)
        print("warm", i, flush=True)
    blocks, summary = [], {}
    for mode in ("full", "isolated"):
        rows = []
        for b in range(len(ARMS)):
            row = {}
            for loc, arm in enumerate(ARMS[b:] + ARMS[:b]):
                row[arm] = window(arm, mode, PERIOD)
                blocks.append(dict(mode=mode, block=b, position=loc, arm=arm, **row[arm]))
            rows.append(row)
            print("round", mode, b, flush=True)
        summary[mode] = {}
        for arm in ARMS:
            wall = [r[arm]["wall_ms"] for r in rows]
            ratios = [r[arm]["wall_ms"] / r["adam"]["wall_ms"] for r in rows]
            summary[mode][arm] = dict(wall_ms=median(wall), paired_ratio=median(ratios),
                paired_range=[min(ratios), max(ratios)],
                cuda_ms=median(r[arm]["cuda_ms"] for r in rows),
                max_extra_bytes=max(r[arm]["extra_peak_bytes"] for r in rows))

    total = WARM + 2 * len(ARMS) * PERIOD
    states, errors = {}, {}
    for arm, (net, opt) in runs.items():
        assert torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all()
        if arm == "adam":
            assert all(int(opt.state[p]["step"]) == total for p in net.parameters())
        elif arm == "fresh1":
            assert opt._graph is not None and opt.audit()["tick"] == total
        else:
            errors[arm] = gram_error(opt)
            if arm == "window":
                assert errors[arm]<1e-3 and opt.param_groups[0]["tick"]==total
            else:
                assert all(s["tick"]==total for s in opt.state.values() if "tick" in s)
        states[arm] = state_bytes(opt)
    result = dict(version=364,gram=errors, device=int(os.environ["DEVICE"]), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, seed=SEED, batch=128,
                  warm=WARM, period=PERIOD, steps_per_arm=total, blocks=blocks,
                  state_bytes=states, summary=summary,
                  scope="Synthetic GPU inputs. BF16 autocast, FP32 weights, global clip 1. "
                        "Default Adam, CUDA graph on fresh1, batched eager fast updates. Full blocks precede isolated "
                        "blocks reusing the last clipped gradient of each arm. All models co-resident. "
                        "Extra peaks exclude preallocated memory and graph pools. No accuracy claim.")
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    tmp.replace(dest)
    print("timing complete", flush=True)


if __name__ == "__main__":
    main()
