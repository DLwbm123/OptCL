"""Ten-task runs with per-task batches for all-seen evaluation."""
from pathlib import Path
import importlib.util
import json
import torch
from operator_step import Block, append

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("stream", OUT.parent / "cifar100_stream_v33/run.py")
stream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream)
live, probe, base, previous = stream.live, stream.probe, stream.base, stream.previous
now = live.now


@torch.no_grad()
def read(model, data, groups, lut, split):
    ids = [split[g] for g in groups]
    rows = [probe.readout(model, data, i) for i in ids]
    x, raw = [torch.cat(segments) for segments in zip(*rows)]
    return x, raw, lut[data.y[torch.cat(ids)]]


def run(data, seed, arm):
    base.SEED = seed
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    memory, stages, matrix, joined = {}, [], [], []
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        start = now()
        previous.expand(model, g*10)
        old = {k: v[:10*g].clone() for k, v in model.fc.state_dict().items()}
        active = g > 0 and arm != "adam"
        batch = live.Batch(data, g) if active else data
        if active:
            opt = Block(model, batch, memory, arm, live)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        elapsed = now()-start
        start = now()
        for ep in range(15):
            assert previous.epoch(model, opt, batch, g, lut, 10*g, ep)["steps"] == 36
        checks = opt.finish() if active else []
        seconds = now()-start
        assert all(torch.equal(v[:g*10], old[k]) for k, v in model.fc.state_dict().items())
        nbytes = sum(a.nbytes+y.nbytes for a, y in memory.values())
        del opt
        start = now()
        if g < 9 and arm != "adam":
            _, new = live.runner.measure(model, data, g, probe.readout, probe.Moments)
            with live.runner.strict():
                memory = append(memory, new)
            del new
        elapsed += now()-start
        peak = torch.cuda.max_memory_allocated()
        _, scores, y = read(model, data, range(g+1), lut, data.decision)
        matrix.append(stream.score(scores, y))
        if arm == "adam":
            _, combined = probe.readout(model, data, torch.cat(data.decision[:g+1]))
            joined.append(stream.score(combined, y))
        stages.append(dict(train=seconds, write=elapsed, peak=peak, added=nbytes, checks=checks))
        result = stream.metrics(matrix)
        base.core.record(f"{seed}-{arm}.json", dict(seed=seed, arm=arm, matrix=matrix, combined=joined,
                                                     stages=stages, result=result))
        print(seed, arm, g+1, round(result["acc"], 2), round(result["last"], 2),
              round(seconds, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("feedback", "window", "adam"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            run(data, base.SEED, arm)
