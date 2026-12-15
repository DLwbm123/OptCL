"""Run only the missing reference on the frozen v166g class orders."""
import gc
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root/"transfer_matrix_v166"))
from engine import base, cfg, setup, competition


def state_info(books):
    from adapter import bytes_of
    body = books.get("backbone", books)
    banks = [item for cb in body["codebooks"].values() for item in cb.frozen_bank]
    centers = sum(int(b.centroids.shape[0]) for b in banks)
    assert centers > 0 and all(base.torch.isfinite(b.centroids).all() for b in banks)
    return dict(bytes=bytes_of(books), banks=len(banks), centers=centers,
                tasks=sorted(set(int(b.task_id) for b in banks)))


def run(order, seed, inputs, ref):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    assert seq.split == "development" and [len(i) for i in seq.fit[:2]] == cfg["fit"]
    assert [len(i) for i in seq.valid[:2]] == cfg["valid"]
    net = base.initialize(seed)
    records, books = [], None
    print("pair",order,seed,flush=True)
    for stage in (0,1):
        base.expand(net,stage*10,seed)
        opt = ref(net,stage,"fogo",books)
        rates = [float(pg["lr"]) for pg in opt.opt.param_groups]
        assert rates == cfg["rates"] and opt.deterministic
        loaded = None
        if stage:
            loaded = state_info(opt.opt.codebook_state_dict())
            prior = records[0]["state"]
            assert all(loaded[k] == prior[k] for k in ("banks","centers","tasks"))
        record = base.run_phase(net,seq,stage,opt,seed,"reference",inputs)
        before = base.now()
        books = opt.end(cfg["steps"][stage])
        record["freeze_seconds"] = base.now()-before
        record["state"] = state_info(books)
        record["loaded"] = loaded
        record["rates"] = rates
        assert record["state"]["tasks"] == list(range(stage+1))
        if stage:
            assert record["state"]["centers"] > loaded["centers"]
            record["competition"] = competition(net,seq,record["score"])
        records.append(record)
        del opt
    return dict(order=order,seed=seed,classes=seq.classes[:2].tolist(),split=seq.split,
                fit=cfg["fit"],valid=cfg["valid"],external={"fogo":records})


if __name__ == "__main__":
    setup()
    parent = json.loads((root/cfg["parent"]/"lock.json").read_text())
    upstream = json.loads((root/"transfer_spectrum_v134"/"lock.json").read_text())
    assert upstream["commit"] == cfg["upstream"] and upstream["lr"]["image"]["reference"] == cfg["rates"][0]
    assert all(parent[k] == cfg[k] for k in ("pairs","dataset","epochs","batch","steps","clip","split"))
    assert cfg["external"] == ["fogo"] and len(cfg["pairs"]) == 24
    inputs = base.Images("train")
    ref = base.load(deterministic=True)
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,run(order,seed,inputs,ref))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
