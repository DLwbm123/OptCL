"""Allocation, pairing, and direction diagnostics for the fixed-sign control."""
import json
import math
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from matrix_text_v388 import records as base
from matrix_text_repeat_v389 import records as source

check_stage = base.check_stage
parent = here.parent/"matrix_text_repeat_v389"


def read(f):
    return json.loads(f.read_text())


def allocation(seconds):
    if seconds < 4300:
        raise ValueError("insufficient time for one complete pair")
    return dict(count=4 if seconds >= 8250 else 2, max_seconds=min(9000,int(seconds)))


def config():
    cfg = base.config()
    p = read(here/"plan.json")
    a = read(here/"allocation.json")
    assert a == allocation(a["max_seconds"])
    assert p["version"] == 390 and p["source_version"] == 389
    assert p["seeds"] == [4201,4238,4275,4312]
    assert p["jobs"] == [[s,"sign"] for s in p["seeds"]]
    assert p["lanes"] == [[0,2],[1,3]]
    assert [p[k] for k in ("min_for_two","min_for_four","max_seconds")] == [4300,8250,9000]
    assert p["stop_bytes"] == 24_000_000_000 and p["min_free_disk"] == 60_000_000_000
    assert (p["check_steps"],p["sign_seed"],p["sign_stride"]) == ([40,900],209893,193939)
    n = a["count"]
    cfg.update(version=390, jobs=p["jobs"][:n], lanes=[lane[:n//2] for lane in p["lanes"]],
               max_seconds=a["max_seconds"], stop_bytes=p["stop_bytes"],
               min_free_disk=p["min_free_disk"])
    cfg["lr"]["sign"] = cfg["lr"]["response"]
    cfg["seed"] = cfg["jobs"][int(os.environ.get("ROW","0"))][0]
    return cfg


def storage(p, cfg, extra=0):
    if extra > 5_550_000_000:
        raise RuntimeError("unexpected checkpoint size")
    base.storage(p, cfg, extra)


def reference(seed, rule):
    old = source.config()
    idx = old["jobs"].index([seed,rule])
    obj = read(parent/"results"/f"strict-run-{idx}.json")
    base.verify(old, idx, obj)
    assert obj["deterministic"] is True
    return obj


def verify(cfg, row, item):
    base.verify(cfg,row,item)
    assert item["rule"] == "sign" and item["deterministic"] is True
    if "ROW" in os.environ:
        assert row == int(os.environ["ROW"]) and cfg["seed"] == item["seed"]
    original = reference(item["seed"],"response")
    base.paired([original,item])
    assert original["device"] == item["device"]
    assert original["stages"][0]["evaluations"][0]["counts"] == item["stages"][0]["evaluations"][0]["counts"]
    marker = read(here/"results"/f"direction-{row}.json")
    assert set(marker) == {"40","900"}
    for parts in marker.values():
        assert {k:z["count"] for k,z in parts.items()} == {"A":1568,"B":1568,"router":196}
        for t in parts.values():
            a, b = t["reference_sq"], t["difference_sq"]
            assert math.isfinite(a) and 0 <= b <= 2*a*(1+1e-8)
            if a:
                assert math.isclose(t["relative"], math.sqrt(b/a), rel_tol=1e-8)
            else:
                assert t["relative"] is None


def paired(items):
    cfg = config()
    assert len({v["seed"] for v in items}) == len(items)
    for v in items:
        verify(cfg, v["row"], v)
