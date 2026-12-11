"""Reproduce only missing v23 suffixes and export paired development logits."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_pycil_v23"
spec = importlib.util.spec_from_file_location("previous", SOURCE / "run.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base = previous.base


@torch.no_grad()
def export(model, data, order, lut, file):
    model.eval()
    ids, targets, scores = [], [], []
    for group in order:
        indices = data.decision[group]
        ids.append(indices.cpu())
        for x, y in data.batches(indices):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            scores.append(logits.float().cpu())
            targets.append(lut[y].cpu())
    logits = torch.cat(scores)
    y = torch.cat(targets)
    assert logits.shape == (1000, 20) and logits.isfinite().all()
    assert torch.equal(y < 10, torch.arange(1000) < 500)
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, ids=torch.cat(ids).numpy(), y=y.numpy(), logits=logits.numpy())
    tmp.replace(file)


def run_arm(data, old, arm):
    order = [old, 1 - old]
    lut = previous.mapping(data, order)
    file = OUT / f"{old}-{arm}.npz"
    if file.exists():
        return
    model = base.model_init()
    checkpoint = OUT / f"{old}-{arm}.pt"
    if old == 0 and arm == "adam":
        checkpoint = SOURCE / "stage2.pt"
    if checkpoint.exists():
        model.fc = nn.Linear(model.fc.in_features, 20).cuda()
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        previous.expand(model, 0)
        model.load_state_dict(torch.load(SOURCE / f"prefix-{old}.pt", weights_only=True))
        layers = []
        if arm == "soft":
            with base.spectral.previous.strict_fp32():
                layers, _ = base.spectral.write(model, data, data.train[old])
            layers = [layer for layer in layers if layer.module is not model.fc]
        previous.expand(model, 10)
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        for ep in range(15):
            previous.epoch(model, opt, data, 1 - old, lut, 10, ep, layers, arm)
        previous.save(model, checkpoint.name)
    export(model, data, order, lut, file)
    print("completed", old, arm, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = base.Images(tasks=10)
    for old in (0, 1):
        for arm in ("adam", "soft"):
            run_arm(data, old, arm)
