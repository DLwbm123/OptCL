"""The frozen v375 training stream with the project's PACS reference factory."""
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from matrix_domains_v245.study import source
from matrix_pair_v377.check import validate, verify, counts, units


def run(plan, index):
    import torch
    assert torch.cuda.device_count() == 1 and int(os.environ["DEVICE"]) == 4
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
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
    from matrix_domain_transfer_v208.trial import model, Domains, cifar
    from matrix_continuous_v361.reference import Reference
    job = plan["jobs"][index]
    kind, order, seed, rule = job
    dest = here/"results"/f"run-{index}.json"
    assert not dest.exists()
    seq = Domains(plan["split"], order if order >= 0 else 2)
    if order >= 0:
        assert set(seq.names) == set(plan["orders"][order])
        seq.names = list(plan["orders"][order])
    else:
        assert seq.names == plan["mixed_order"]
    net = model(kind, seed)
    assert net.fc.out_features == 7
    ids = tuple(map(id, net.parameters()))
    step = Reference(net, kind, seq)
    stages, history = [], []
    start = cifar.now()
    print("begin", index, flush=True)

    def begin(t):
        net.zero_grad(set_to_none=True)
        step.begin(t)
        covered = [p for g in step.active.param_groups for p in g["params"]]
        def mapping(items):
            return sorted((p.data_ptr(), p.numel()) for p in items)
        assert mapping(covered) == mapping(net.parameters())
        assert step.rates == plan["rates"]
        return net.fc.weight.detach().clone()

    def record(ep, tick, ev):
        assert tuple(map(id, net.parameters())) == ids
        assert torch.stack([torch.isfinite(v).all() for v in net.parameters()]).all()
        assert ev["total"] == [counts[n] for n in seq.names[:len(ev["hits"])]]
        stages.append(dict(epoch=ep, tick=tick, peak=torch.cuda.max_memory_allocated(), **ev))
        print("counts", index, tick, ev["hits"], round(cifar.now()-start,2), flush=True)

    steps = 0
    if order >= 0:
        for j, name in enumerate(seq.names):
            seq.enter(j)
            assert seq.steps == units[name]
            torch.cuda.reset_peak_memory_stats()
            initial = begin(j)
            for ep in range(plan["epochs"]):
                seq.epoch(net, step, j, seed, ep)
            assert not torch.equal(initial, net.fc.weight)
            del initial, seq.current
            history.append(step.finish())
            steps += history[-1]["steps"]
            assert history[-1]["steps"] == 15 * units[name]
            record(15, steps, seq.evaluate(net, j))
    else:
        parts = [seq.load(n,"train") for n in seq.names]
        seq.current = tuple(torch.cat(group) for group in zip(*parts))
        del parts
        assert len(seq.current[1]) == 6390
        seq.steps = 50
        torch.cuda.reset_peak_memory_stats()
        initial = begin(0)
        for ep in range(plan["epochs"]):
            seq.epoch(net, step, 0, seed, ep)
            if ep+1 in (1,5,10,15):
                assert step.steps == (ep+1) * 50 and step.t == 0
                seq.tests = []
                for j in range(4):
                    ev = seq.evaluate(net,j)
                record(ep+1, step.steps, ev)
                torch.cuda.reset_peak_memory_stats()
        assert not torch.equal(initial, net.fc.weight)
        del initial, seq.current
        history.append(step.finish())
        steps = history[0]["steps"]

    result = dict(version=377, device=4, row=index, job=job, split=seq.split,
                  sequence=seq.names, stages=stages, tick=steps, elapsed=cifar.now()-start,
                  parameters=sum(p.numel() for p in net.parameters()), history=history,
                  profile="sketch_first" if seq.names[0] == "sketch" else "default")
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(index,tmp)
    tmp.replace(dest)
    print("done", index, round(result["elapsed"],2), flush=True)


if __name__ == "__main__":
    p = validate()
    if os.environ.get("JOB") == "run":
        run(p, int(os.environ["ROW"]))
    else:
        print("planned", len(p["jobs"]))
