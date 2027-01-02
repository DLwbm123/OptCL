"""Protocol checks and recomputation from counts. No ML packages are needed here."""
from pathlib import Path
import json
import math
import shutil
import statistics
import subprocess
import time

root = Path(__file__).resolve().parent


def config():
    cfg = json.loads((root / "plan.json").read_text())
    assert __debug__
    assert cfg["version"] == 388 and cfg["order"] == ["1572","363","1290","181","002","1510","639","1729"]
    assert cfg["seed"] == 42 and cfg["jobs"] == [[42,"fogo"],[42,"response"],[42,"adamw"]]
    assert cfg["lanes"] == [[0],[1,2]]
    assert cfg["epochs"] == 5 and cfg["batch"] == 32 and cfg["steps"] == 905
    assert sum(cfg["train"]) == 5640 and sum(cfg["test"]) == 581
    assert cfg["max_seconds"] <= 86400 and cfg["stop_bytes"] <= 32_000_000_000
    assert cfg["lr"] == {"response":5e-5, "adamw":5e-5, "fogo":2e-4}
    return cfg


def storage(p, cfg, extra=0):
    if (p / "hold").exists():
        raise RuntimeError("operator hold")
    start = int((p / "start.epoch").read_text())
    if time.time() >= start + cfg["max_seconds"] - 135:
        raise RuntimeError("global deadline")
    if shutil.disk_usage(p).free - extra < cfg["min_free_disk"]:
        raise RuntimeError("free space guard")
    used = int(subprocess.check_output(["du", "-s", "--block-size=1", "."], cwd=p).split()[0])
    if used + extra >= cfg["stop_bytes"]:
        raise RuntimeError("storage guard")


def metric(v):
    m, a, b = v
    assert all(type(t) is int for t in v) and 0 <= m <= min(a, b)
    return 200*m / max(a+b, 1)


def check_stage(cfg, rule, k, s):
    assert s["stage"] == k and s["task"] == cfg["order"][k]
    ops = [cfg["epochs"] * math.ceil(n/cfg["batch"]) for n in cfg["train"]]
    assert s["steps"] == ops[k] and s["tick"] == sum(ops[:k+1])
    assert len(s["epochs"]) == cfg["epochs"]
    assert s["frozen"] > 0 if rule == "fogo" else s["frozen"] == 0
    assert 0 < s["updates"] <= s["training"] and s["state_bytes"] > 0
    for i, ep in enumerate(s["epochs"]):
        assert ep["steps"]*cfg["epochs"] == ops[k] and ep["epoch"] == i+1
        assert all(math.isfinite(z) and z >= 0 for z in ep["means"])
    assert s["peak_allocated"] <= s["peak_reserved"] and s["peak_allocated"] > 15_000_000_000
    assert len(s["evaluations"]) == k+1
    for i, ev in enumerate(s["evaluations"]):
        assert ev["n"] == cfg["test"][i] == len(ev["counts"])
        scores = []
        for x in ev["counts"]:
            assert len(x) == 8 and x[1] == x[4]
            assert 0 <= x[6] <= cfg["max_target"] and x[7] in (0, 1)
            assert x[7] or x[6] == cfg["max_target"]
            best, primary = metric(x[:3]), metric(x[3:6])
            assert best >= primary
            if cfg["order"][i] != "002":
                assert best == primary
            scores.append(best)
        assert abs(statistics.mean(scores) - ev["mean"]) < 1e-8


def verify(cfg, row, d):
    assert (d["row"], d["seed"], d["rule"]) == (row, *cfg["jobs"][row])
    assert d["lr"] == cfg["lr"][d["rule"]] and d["version"] == cfg["version"]
    assert d["backbone"] == cfg["backbone"]
    assert d["base_params"] == 7615616512 and d["trainable"] == 89800704
    assert d["banks"] == 196 and d["matrices"] == 3332 and len(d["stages"]) == 8
    assert len(d["audit"]) == 16 and len(d["schedule"]) == 8
    assert all(math.isfinite(v) for v in d["initial"])
    assert sum(t["tokens"] for t in d["schedule"]) == 7975525
    assert sum(t["answers"] for t in d["schedule"]) == 308195
    assert sum(s["steps"] for s in d["stages"]) == 905
    assert sum(ev["n"] for s in d["stages"] for ev in s["evaluations"]) == 2511
    for k, s in enumerate(d["stages"]):
        check_stage(cfg, d["rule"], k, s)


def paired(records):
    first = records[0]
    for other in records[1:]:
        for key in ("audit", "schedule", "seed", "trainable", "base_params", "matrices", "banks"):
            assert first[key] == other[key], key
        for x, y in zip(first["initial"], other["initial"], strict=True):
            assert math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6), (x,y)
    arms = {d["rule"]: d for d in records}
    if "response" in arms and "adamw" in arms:
        # Before step 45 the correction has never been applied.
        def first_counts(d):
            return d["stages"][0]["evaluations"][0]["counts"]
        assert first_counts(arms["response"]) == first_counts(arms["adamw"])
