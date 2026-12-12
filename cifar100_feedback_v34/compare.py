"""Reconcile the BF16 evaluation batches at fixed weights and aggregate responses."""
import json
from statistics import mean
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())


def seen(matrix):
    return [[v["seen"] for v in row] for row in matrix]


def main():
    old = ROOT.parent / "cifar100_pycil_v23/results"
    first = read(old / "0-adam.json")
    v23 = [[first["switch"]["seen"]], [first["curve"][-1][k]["seen"] for k in ("old", "new")]]
    v23.extend(seen(read(old / "continuation.json")))
    v33 = seen(read(ROOT.parent / "cifar100_stream_v33/results/316100-adam.json")["matrices"]["raw"])
    current = read(ROOT / "results/316100-adam.json")
    assert seen(current["matrix"]) == v23
    assert seen(current["combined"]) == v33
    changes = [(t+1, i+1, x, y) for t, (a, b) in enumerate(zip(v23, v33))
               for i, (x, y) in enumerate(zip(a, b)) if x != y]
    print("Cells differing at identical weights (stage, group, separate, combined)", changes)
    for arm in ("adam", "feedback", "window"):
        data = read(ROOT / f"results/316100-{arm}.json")
        stages = data["stages"]
        print(arm, {k: round(v, 3) for k, v in data["result"].items()},
              "seconds", [round(sum(v[k] for v in stages), 2) for k in ("train", "write")])
        checks = [r for v in stages for r in v["checks"]]
        if checks:
            print("old error decreases", sum(r[0] >= r[1] for r in checks), len(checks),
                  "mean relative change", mean(r[1]/r[0] for r in checks),
                  "max new leak", max(r[3]/r[2] for r in checks))


if __name__ == "__main__":
    main()
