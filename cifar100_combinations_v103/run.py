"""Two matched baseline arms. Reuse the locked combination trial verbatim."""
from pathlib import Path
from itertools import product
import sys
import json
import torch

OUT = Path.cwd()
PARENT = OUT.parent / "cifar100_combinations_v102"
sys.path[:0] = [str(OUT.parent), str(PARENT)]
from cifar100_combinations_v102.run import trial, Images, Sequence  # noqa: E402


class Baseline(torch.optim.Adam):
    def end(self, expected_steps):
        # Only the interface differs from torch.optim.Adam. No persistent dictionary.
        assert self.state
        assert all(int(state["step"]) == expected_steps for state in self.state.values())
        return None


def check(config, original):
    assert config["arms"] == ["ewc-adam", "der-adam"]
    assert config["optimizer"] == dict(name="Adam", lr=2.5e-5, betas=[.9, .999],
                                       eps=1e-8, weight_decay=0)
    for k in original:
        if k not in ("version", "arms", "commit"):
            assert original[k] == config[k], k


def build(cl, method, model, stage, books):
    assert cl in ("ewc", "der") and method == "adam" and books is None
    return Baseline(model.parameters(), lr=2.5e-5)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = json.loads((OUT / "lock.json").read_text())
    check(cfg, json.loads((PARENT / "lock.json").read_text()))
    train, test = Images("train"), Images("test")
    for i, (order, seed) in enumerate(product(cfg["orders"], cfg["seeds"])):
        seq = Sequence(train, order, test)
        assert seq.steps == 40 and seq.split == "official"
        for arm in cfg["arms"][::1 if i % 2 == 0 else -1]:
            path = OUT / f"{order}-{seed}-{arm}.json"
            if path.exists():
                obj = json.loads(path.read_text())
                assert (order, seed, arm, seq.split) == (
                    obj["order"], obj["seed"], obj["arm"], obj["split"])
                if len(obj["stages"]) == 10:
                    continue
            trial(seq, seed, arm, build, cfg, path)


if __name__ == "__main__":
    main()
