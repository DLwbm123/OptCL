"""Train the secondary coordinate-wise control on the original paired streams."""
import gc
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root/"transfer_matrix_v166"))
from engine import base, cfg, setup, competition


def run(order, seed, inputs):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    assert seq.split == "development" and [len(i) for i in seq.fit[:2]] == cfg["fit"]
    assert [len(i) for i in seq.valid[:2]] == cfg["valid"]
    net = base.initialize(seed)
    records = []
    print("pair", order, seed, flush=True)
    for stage in (0, 1):
        base.expand(net, stage*10, seed)
        opt = base.torch.optim.Adam(net.parameters(), lr=cfg["adam_rate"])
        group, = opt.param_groups
        assert group["lr"] == 2.5e-5 and group["weight_decay"] == 0
        assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
        record = base.run_phase(net, seq, stage, opt, seed, "reference", inputs)
        record["settings"] = {k: group[k] for k in ("lr", "betas", "eps", "weight_decay")}
        if stage:
            record["competition"] = competition(net, seq, record["score"])
        records.append(record)
        del opt
    return dict(order=order, seed=seed, classes=seq.classes[:2].tolist(), split=seq.split,
                fit=cfg["fit"], valid=cfg["valid"], external={"adam": records})


if __name__ == "__main__":
    setup()
    for key in ("parent", "reference_run"):
        source = json.loads((root/cfg[key]/"lock.json").read_text())
        assert all(source[k] == cfg[k] for k in ("pairs","dataset","epochs","batch","steps","clip","split"))
    assert cfg["external"] == ["adam"] and len(cfg["pairs"]) == 24
    inputs = base.Images("train")
    for order, seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file, run(order, seed, inputs))
            gc.collect()
            print("complete", order, flush=True)
    print("done", flush=True)
