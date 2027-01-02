"""Recompute the first gradient with and without deterministic algorithms, without any step."""
from pathlib import Path
import json
import os
import random
import sys
import time
here = Path(__file__).resolve().parent
os.chdir(here)
sys.path.insert(0, str(here/"vendor"))
sys.path.insert(0, str(here))
from records import config, storage
import torch
from transformers import AutoTokenizer
from inputs import load, steps, blocks
from network import build, backward


def trial(cfg, group, net, banks, params, tok, deterministic):
    torch.use_deterministic_algorithms(deterministic)
    reference, values = None, []
    for i in range(3):
        storage(here, cfg)
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        net.zero_grad(set_to_none=True)
        n = sum(len(y) for _, y in group)
        losses = [backward(net, banks, [group[i] for i in b], tok, cfg, n, len(group))
                  for b in blocks(group, cfg, True)]
        ce, aux = torch.stack(losses).sum(0).tolist()
        g = torch.cat([p.grad.flatten() for p in params])
        assert torch.isfinite(g).all()
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"], error_if_nonfinite=True).item()
        if i == 0:
            reference = g
        d = torch.linalg.vector_norm(g-reference) / torch.linalg.vector_norm(reference)
        x = dict(iteration=i, initial=[ce,aux,norm], relative_l2=d.item())
        values.append(x)
        print("gradient", int(deterministic), i, x, flush=True)
    return values


def main():
    cfg = config()
    storage(here, cfg)
    torch.set_num_threads(1)
    free, total = torch.cuda.mem_get_info()
    assert torch.cuda.device_count() == 1 and free > (cfg["min_free_mib"]-1200)*2**20
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_limit_mib"]*2**20/total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained("weights", local_files_only=True, trust_remote_code=False)
    tasks, _ = load(cfg, tok)
    group = next(steps(tasks[0][0], 0, 0, cfg))
    net, banks, params = build("weights", cfg)
    net.train()
    out = dict(seed=cfg["seed"], trainable=sum(p.numel() for p in params),
               data=len(group), steps=0, torch=str(torch.__version__))
    out["original"] = trial(cfg, group, net, banks, params, tok, False)
    out["deterministic"] = trial(cfg, group, net, banks, params, tok, True)
    path = here/"results"/"numerics.json"
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    eligible(out)
    print("diagnostic complete", int(time.time()), flush=True)


def eligible(out):
    import math
    a = out["deterministic"]
    assert len(a) == 3 and out["steps"] == 0
    assert all(x["relative_l2"] <= 1e-6 for x in a)
    for row in a[1:]:
        assert all(math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6) for x,y in
                   zip(a[0]["initial"], row["initial"], strict=True))


if __name__ == "__main__":
    main()
