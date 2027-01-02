"""Extend the seed-42 checks to fresh seeds, always comparing within a training seed."""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from matrix_text_v388 import records as previous

check_stage = previous.check_stage


def config():
    cfg = previous.config()
    plan = json.loads((here/"plan.json").read_text())
    assert plan["version"] == 389 and plan["source_version"] == cfg["version"]
    seeds = plan["seeds"]
    assert seeds == [4201 + 37*i for i in range(6)]
    # The shared loader shuffles each epoch with seed + 1009*task + epoch.
    assert len({s + 1009*j + e for s in [42]+seeds for j in range(8) for e in range(5)}) == 280
    assert plan["primary"] == "response-adamw" and plan["mode"] == "deterministic"
    assert plan["practical_delta"] == 1
    assert plan["max_seconds"] == 46800 and plan["stop_bytes"] == 41000000000
    assert plan["min_free_disk"] == 60000000000
    assert plan["lanes"] == [[0,1,4,5,8,9,12], [2,3,6,7,10,11,13]]
    for j, seed in enumerate(seeds):
        directions = ("response", "adamw") if j in (0,3,4) else ("adamw", "response")
        assert plan["jobs"][2*j:2*j+2] == [[seed, rule] for rule in directions]
    assert plan["jobs"][12:] == [[seed, "fogo"] for seed in seeds[:2]]
    for key in ("version","jobs","lanes","max_seconds","stop_bytes","min_free_disk","seeds"):
        cfg[key] = plan[key]
    # Both the initialization and data order must use the current row's seed.
    cfg["seed"] = cfg["jobs"][int(os.environ.get("ROW","0"))][0]
    return cfg


def storage(p, cfg, extra=0):
    if extra > 5_550_000_000:
        raise RuntimeError("unexpected checkpoint size")
    previous.storage(p, cfg, extra)


def verify(cfg, row, item):
    previous.verify(cfg, row, item)
    assert item["deterministic"] is True
    if "ROW" in os.environ:
        assert item["seed"] == cfg["seed"] and row == int(os.environ["ROW"])
        return
    # A complete row is already durable on disk before the supervisor runs this check.
    peers = [item]
    for j, (s, _) in enumerate(cfg["jobs"]):
        if s == item["seed"] and j < row:
            peer = json.loads((here / "results" / f"strict-run-{j}.json").read_text())
            previous.verify(cfg, j, peer)
            assert peer["deterministic"] is True
            peers.append(peer)
    previous.paired(peers)


def paired(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["seed"]].append(r)
    for batch in groups.values():
        assert len({x["rule"] for x in batch}) == len(batch)
        previous.paired(batch)
