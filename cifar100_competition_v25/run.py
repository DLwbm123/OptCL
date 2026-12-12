"""Read v23/v24 checkpoints and test common-row changes without training."""
import importlib.util
import json
from pathlib import Path

import torch
from torch import nn

from shift import Moments, fit, match_means

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_pycil_v23"
spec = importlib.util.spec_from_file_location("previous", SOURCE / "run.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base = previous.base


@torch.no_grad()
def readout(model, data, indices):
    model.eval()
    features, logits = [], []

    def observe(head, inputs):
        features.append(inputs[0].float())

    handle = model.fc.register_forward_pre_hook(observe)
    try:
        for x, _ in data.batches(indices):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(model(x).float())
    finally:
        handle.remove()
    return torch.cat(features), torch.cat(logits)


def evaluate(scores, y, offset):
    adjusted = scores.clone()
    adjusted[:, 10:] += offset[:, None]
    is_new = y >= 10
    prediction = adjusted.argmax(1)
    result = {}
    for name, mask in (("old", ~is_new), ("new", is_new)):
        result[name] = dict(
            seen=100 * int((prediction[mask] == y[mask]).sum()) / int(mask.sum()),
            offset=float(offset[mask].mean()),
            cross=100 * int(((prediction[mask] >= 10) != is_new[mask]).sum()) / int(mask.sum()),
        )
    result["within_changes"] = int((adjusted[:, 10:].argmax(1) != scores[:, 10:].argmax(1)).sum())
    return result


@torch.no_grad()
def study(data, old):
    new = 1 - old
    model = base.model_init()
    previous.expand(model, 0)
    model.load_state_dict(torch.load(SOURCE / f"prefix-{old}.pt", weights_only=True))
    history = Moments.measure(*readout(model, data, data.train[old]))
    initial = Moments.measure(*readout(model, data, data.train[new]))
    model.fc = nn.Linear(model.fc.in_features, 20).cuda()
    lut = previous.mapping(data, (old, new))
    indices = torch.cat((data.decision[old], data.decision[new]))
    y = lut[data.y[indices]]
    for arm in ("adam", "soft"):
        checkpoint = OUT.parent / "cifar100_offset_v24" / f"{old}-{arm}.pt"
        if old == 0 and arm == "adam":
            checkpoint = SOURCE / "stage2.pt"
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        current = Moments.measure(*readout(model, data, data.train[new]))
        x, scores = readout(model, data, indices)
        slope, intercept = match_means(model.fc)
        shift = x @ slope + intercept
        metrics = {"raw": evaluate(scores, y, torch.zeros_like(shift)),
                   "centered": evaluate(scores, y, shift)}
        ref = json.loads((SOURCE / f"{old}-{arm}.json").read_text())["curve"][-1]
        for side in ("old", "new"):
            assert metrics["raw"][side]["seen"] == ref[side]["seen"]
        for name, moments in (("start", initial), ("end", current)):
            w, b = fit(history, moments)
            signal = x @ w + b
            row = evaluate(scores, y, shift + history.scale.float() * signal)
            row["train_old"] = float(history.mean @ w.double() + b)
            row["train_new"] = float(moments.mean @ w.double() + b)
            for key, selected in (("old", y < 10), ("new", y >= 10)):
                row[key]["signal"] = float(signal[selected].mean())
                row[key]["side_acc"] = 100 * int(((signal[selected] > 0) == (y[selected] >= 10)).sum()) / 500
            metrics[name] = row
        base.core.record(f"{old}-{arm}.json", dict(scale=float(history.scale), diagnostics=metrics))
        print(old, arm, {k: [r["old"]["seen"], r["new"]["seen"]] for k, r in metrics.items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = base.Images(tasks=10)
    for old in (0, 1):
        study(data, old)
