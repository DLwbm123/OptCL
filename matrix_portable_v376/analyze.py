"""Recompute all three tables on a machine with only the standard library."""
from pathlib import Path
import csv
import json
from statistics import median
from collections import Counter

here = Path(__file__).resolve().parent
out = here/"results"


def verify(i, path):
    plan = json.loads((here/"plan.json").read_text())
    obj = json.loads(path.read_text())
    assert obj["version"] == 376 and obj["device"] == 4
    assert obj["row"] == i and obj["job"] == plan["jobs"][i]
    assert obj["steps"] == 660 and 0 <= obj["gram"] < .001
    assert len(obj["wall"]) == 40 and len(obj["events"]) == 400
    test = obj["audit"]
    assert (test["steps"], test["restart"], test["after"]) == (120, 57, 63)
    assert len(test["state"]) == 2 and test["parameter_error"] == [0, 0]
    assert all(r["tensors"] > 0 and r["maximum"] == 0 for r in test["state"])
    assert test["gram"] < .001 and test["movement"] > 0 and test["corrections"] > 0
    return obj


def write(name, rows):
    with (out/(name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parity, costs, phases = [], [], []
    arms = ["adam", "portable"]
    for i in range(2):
        obj = verify(i, out/f"run-{i}.json")
        name = obj["job"]
        a = obj["audit"]
        parity.append(dict(model=name, parameters=a["parameters"], tensors=a["tensors"],
                           steps=a["steps"], after_reload=a["after"],
                           parameter_error=a["parameter_error"][0], reload_error=a["parameter_error"][1],
                           state_tensors=a["state"][0]["tensors"],
                           state_error=max(s["maximum"] for s in a["state"]), gram=a["gram"]))
        for mode in ["full", "isolated"]:
            blocks = {(r["arm"], r["block"]): r["ms"] for r in obj["wall"] if r["mode"] == mode}
            assert len(blocks) == 20 and min(blocks.values()) > 0
            ratios = [blocks["portable", j] / blocks["adam", j] for j in range(10)]
            costs.append(dict(model=name, mode=mode, ratio=median(ratios),
                              low=min(ratios), high=max(ratios),
                              **{arm+"_ms":median(blocks[arm, j] for j in range(10)) for arm in arms},
                              **{arm+"_MiB":obj["state_bytes"][arm]/2**20 for arm in arms}))
        counts = dict(ordinary=140, sample=20, correct=30, merge=10)
        for arm in arms:
            rows = [r for r in obj["events"] if r["arm"] == arm]
            assert [r["tick"] for r in rows] == list(range(461,661))
            assert Counter(r["phase"] for r in rows) == counts and min(r["ms"] for r in rows) > 0
        def total(arm, phase=None):
            return sum(r["ms"] for r in obj["events"] if r["arm"] == arm
                       and (phase is None or r["phase"] == phase))
        extra = total("portable") - total("adam")
        for phase, n in counts.items():
            ref, cur = (total(arm, phase) for arm in arms)
            phases.append(dict(model=name, phase=phase, n=n,
                               adam_ms=ref/n, portable_ms=cur/n, share=cur/total("portable"),
                               excess_ms_per_step=(cur-ref)/200, excess_share=(cur-ref)/extra if extra else ""))
    write("parity", parity)
    write("cost", costs)
    write("phases", phases)


if __name__ == "__main__":
    main()
