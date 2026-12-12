"""Optimizer checks on the same single development stream as the new method."""
from pathlib import Path
import importlib.util
import json
import sys

import torch
from adapter import Reference, bytes_of

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_feedback_v34"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("seq", SOURCE / "run.py")
seq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seq)
base, previous, now = seq.base, seq.previous, seq.now


def train(data, arm):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    stages, matrix, books = [], [], None
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        previous.expand(model, 10*g)
        head = model.fc
        old = {k: v[:g*10].clone() for k, v in head.state_dict().items()}
        new = head.weight[-10:].detach().clone()
        start = now()
        opt = Reference(model, g, arm, books, base.core.v)
        books = None
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, 10*g, ep)["steps"] == 36
        books = opt.end()
        seconds = now()-start
        peak = torch.cuda.max_memory_allocated()
        state = base.core.v.numeric_bytes([opt.opt, books], model)
        diff = float((head.weight[-10:].detach() - new).norm())
        assert all(torch.equal(v[:g*10], old[k]) for k, v in head.state_dict().items()) and diff > 0
        rates = [pg["lr"] for pg in opt.opt.param_groups]
        del opt
        _, raw, y = seq.read(model, data, range(g+1), lut, data.decision)
        matrix.append(seq.stream.score(raw, y))
        stages.append(dict(train=seconds, peak=peak, state=state, book_bytes=bytes_of(books),
                           change=diff, rates=rates))
        result = seq.stream.metrics(matrix)
        base.core.record(f"{base.SEED}-{arm}.json", dict(seed=base.SEED, arm=arm, matrix=matrix,
                                                         stages=stages, result=result))
        print("progress", arm, g+1, round(result["acc"], 2), round(result["last"], 2),
              round(seconds, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("fogo", "muon", "class"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, arm)
