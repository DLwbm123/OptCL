"""Paired CIFAR-100 ablations. Use the original v231 trainer protocol and evaluation.

Rows 0:6 disable only the bilateral penalty. Rows 6:12 repeat the corresponding
parent, retaining the penalty. JOB=run executes exactly one row, never a queue.
"""
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from matrix_transfer_v231.study import read, validate as parent_plan


ARMS = (
    (236, "matrix_pool_v236", "pooled"),
    (244, "matrix_dual_v244", "dual"),
    (257, "matrix_competition_v257", "pressure"),
)


def specification(row):
    if not __debug__ or not 0 <= row < 12:
        raise ValueError("expected row 0..11 with assertions enabled")
    model = row % 2
    enabled = row >= 6
    version, path, rule = ARMS[(row % 6) // 2]
    directory = ROOT / path
    plan = parent_plan(directory)
    source = read(directory / "results" / f"run-{model}.json")
    assert plan["version"] == version and plan["graph"] is True
    assert plan["jobs"][model] == source["job"] == [version, model, 0, 6561, 495101]
    assert plan["models"][model] == source["model"]
    assert plan["rules"][model] == source["rule"] == rule
    assert source["phase"] == version and source["split"] == "development"
    assert [source["order"], source["seed"]] == [6561, 495101]
    assert len(source["stages"]) == 10
    assert source["parameters"] == plan["parameters"][model]
    assert source["parameters"]["penalty"] == 128
    assert source["parameters"]["split"] and source["parameters"]["guard"]
    params = dict(source["parameters"])
    if not enabled:
        params["penalty"] = 0
    return plan, source, params


class OldReadout:
    """Observe the original evaluator's one forward pass, never the training batches."""

    def __init__(self, seq):
        self.seq = seq
        self.hits = None

    def evaluate(self, model, stage):
        assert self.hits is None
        features, logits, labels = self.seq.evaluate(model, stage)
        self.hits = []
        if stage:
            n = stage * 500
            assert labels.shape == ((stage + 1) * 500,)
            assert all((labels[i*500:(i+1)*500] // 10 == i).all().item()
                       for i in range(stage + 1))
            pred = logits[:n, :stage*10].argmax(-1)
            self.hits = (pred == labels[:n]).view(stage, 500).sum(1).tolist()
        return features, logits, labels


def evaluate_once(evaluate, net, seq, t):
    readout = OldReadout(seq)
    ev = evaluate(net, readout, t)
    ev["hits"] = ev.pop("seen")
    ev["total"] = [500]*(t+1)
    old = readout.hits
    assert len(old) == t
    ev["old_only_hits"] = old
    ev["old_to_new_loss"] = [a - b for a,b in zip(old, ev["hits"][:t], strict=True)]
    for i in range(t):
        assert ev["hits"][i] <= old[i] <= ev["within"][i]
        assert 0 <= ev["old_to_new_loss"][i] <= ev["groups"][i][t]
    return ev


def differences(stage, reference):
    # Check all original non-resource fields, including the complete step summary.
    return [k for k, v in reference.items() if k not in ("peak", "loop") and stage[k] != v]


def paired_reference(i, directory, source, params):
    if i < 6:
        return None
    prior = read(directory / f"run-{i-6}.json")
    version, m, j, order, seed = source["job"]
    assert prior["row"] == i-6 and prior["penalty_on"] is False
    assert prior["phase"] == 357 and prior["parent_version"] == version
    assert prior["job"] == [357,m,j,order,seed]
    assert prior["device"] == 2 and prior["model"] == source["model"]
    assert prior["sequence"] == source["sequence"] and prior["split"] == source["split"]
    assert prior["parameters"] == dict(params, penalty=0)
    assert len(prior["stages"]) == 10
    return prior["stages"][0]


def store(path, data):
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix(".part")
    with part.open("x") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")
    part.replace(path)


def run(i):
    plan, ref, params = specification(i)
    device = int(os.environ["DEVICE"])
    assert device == 2
    version, m, j, order, seed = ref["job"]
    kind = plan["models"][m]
    dst = HERE / "results" / f"run-{i}.json"
    mismatch = dst.with_name(f"mismatch-{i}.json")
    pair_mismatch = dst.with_name(f"pair-mismatch-{i}.json")
    dst.parent.mkdir(exist_ok=True)
    for p in (dst, mismatch, pair_mismatch):
        if p.exists() or p.with_suffix(".part").exists():
            raise FileExistsError(p)
    pair = paired_reference(i, dst.parent, ref, params)

    from matrix_pool_v236.optimizer import PooledMetric
    from matrix_dual_v244.optimizer import DualMetric
    from matrix_competition_v257.optimizer import CompetitionMetric
    optimizer = {236: PooledMetric, 244: DualMetric, 257: CompetitionMetric}[version]
    os.chdir(ROOT/"transfer_matrix_v169")
    import torch
    from torch import nn
    from matrix_standalone_v204.trial import build, cifar, evaluate
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.10, 0)
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
    assert uuid == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    assert (cifar.OUT/"data"/"train").samefile("data/train")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("start", i, device, flush=True)
    images = cifar.Images("train")
    seq = cifar.Sequence(images,order)
    assert seq.evalset is images and not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
    assert seq.split==plan["split"] and seq.steps==plan["batches"]
    assert seq.classes.tolist() == ref["sequence"]
    net = build(kind,seed)
    stages = []
    keep = {}
    start = cifar.now()

    # Keep the original v231 adapter: the trainer owns all classifier expansion,
    # old rows remain frozen, and only the head slices lose state at a switch.
    class Adapter:
        def __init__(self,k,carried):
            self.known = k
            self.alias = []
            active = []
            head = set(net.fc.parameters())
            for p in net.parameters():
                if p in head:
                    q = nn.Parameter(p.detach()[k:])
                    assert q.size(0)==10
                    self.alias.append((p,q))
                    active.append(q)
                else:
                    active.append(p)
            self.op = optimizer(active,lr=plan["rate"],**params)
            if k:
                assert set(carried)==set(net.parameters())-head
                for p,state in carried.items():
                    self.op.state[p] = state
            self.calls = 0

        def zero_grad(self):
            net.zero_grad(set_to_none=False)

        def step(self):
            for p,q in self.alias:
                q.grad = p.grad[self.known:]
            self.op.step(graph=plan["graph"])
            self.calls += 1

        def close(self):
            data = self.op.finish_task()
            assert data["min_steps"]==data["steps"]==self.calls==540
            retained = {p:self.op.state[p] for p in set(net.parameters())-set(net.fc.parameters())}
            size = sum(q.nbytes for state in retained.values() for q in state.values() if isinstance(q,torch.Tensor))
            assert size <= data["history_bytes"]
            return retained,size,data

    obj = dict(job=[357,m,j,order,seed], model=kind, device=device, split=seq.split,
               order=order, seed=seed, sequence=seq.classes.tolist(), row=i,
               rule=ref["rule"], parameters=params, phase=357, parent_version=version,
               penalty_on=i >= 6, stages=stages, pair_first_match=None)
    for t in range(plan["tasks"]):
        k = t*10
        cifar.expand(net,k,seed)
        saved = [p.detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt = Adapter(k,keep)
        before = cifar.now()
        for epoch in range(plan["epochs"]):
            cifar.epoch(net,opt,seq,t,seed,epoch)
        elapsed = cifar.now()-before
        assert all(torch.equal(a[:k],p[:k]) for a,p in zip(saved,net.fc.parameters(),strict=True))
        assert not torch.equal(saved[0][k:],net.fc.weight[k:])
        keep,size,stats = opt.close()
        peak = torch.cuda.max_memory_allocated()
        del opt,saved
        net.zero_grad(set_to_none=True)
        ev = evaluate_once(evaluate,net,seq,t)
        stages.append(dict(stage=t+1,loop=elapsed,peak=peak,frozen=k,nparam=sum(p.numel() for p in net.parameters()),
                           checks=stats,state=size,steps=stats["steps"],**ev))
        print("counts",i,t+1,ev["hits"],ev["within"],round(elapsed,2),flush=True)
        if t == 0:
            diff = differences(stages[0], ref["stages"][0])
            obj["first_match"] = not diff
            obj["mismatch_fields"] = diff
            if pair is not None:
                pair_diff = differences(stages[0], pair)
                obj["pair_first_match"] = not pair_diff
            print("first", i, int(not diff), flush=True)
            if diff:
                store(mismatch, dict(obj, elapsed=cifar.now()-start, reference=ref["stages"][0]))
            if pair is not None:
                print("pair", i, int(not pair_diff), flush=True)
                if pair_diff:
                    store(pair_mismatch, dict(obj, elapsed=cifar.now()-start,
                                               pair_mismatch_fields=pair_diff, reference=pair))
                    raise RuntimeError("paired first stages disagree: " + ", ".join(pair_diff))
    obj["elapsed"] = cifar.now()-start
    store(dst, obj)
    print("done",i,round(obj["elapsed"],2),flush=True)


if __name__ == "__main__":
    if os.getenv("JOB") == "run":
        run(int(os.environ["ROW"]))
    else:
        for row in range(12):
            specification(row)
        print("12 validated rows, no training started")
