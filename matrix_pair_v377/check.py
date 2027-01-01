"""Schedule, boundary and denominator checks. Standard library only."""
from pathlib import Path
import json
import math

here = Path(__file__).resolve().parent
parent = here.parent / "matrix_balanced_v375"
units = dict(art_painting=11, photo=9, cartoon=12, sketch=20)
counts = dict(art_painting=164, photo=135, cartoon=188, sketch=313)
models = ("cnn", "transformer")


def validate():
    p = json.loads((here / "plan.json").read_text())
    q = json.loads((parent / "plan.json").read_text())
    assert __debug__ and p["frozen"] and p["version"] == 377 and q["version"] == p["parent"] == 375
    assert p["split"] == "decision" and p["epochs"] == 15 and p["batch_size"] == 128
    assert p["resolution"] == 96 and p["primary"] == "identity" and p["lr_adam"] == 5e-5
    assert p["rates"] == [5e-5, 5e-5, 5e-6] and p["memory_fraction"] == .1
    for field in ("split", "epochs", "batch_size", "resolution", "seeds", "orders",
                  "mixed_order", "constant", "primary", "lr_adam"):
        assert p[field] == q[field]
    assert len(set(p["seeds"])) == 8 and len(p["orders"]) == 4
    assert p["mixed_order"] == list(units)
    keys = {(m, o, s) for m in models for o in [-1,0,1,2,3] for s in p["seeds"]}
    for a in ["identity", "adam"]:
        assert keys == {tuple(job[:3]) for job in q["jobs"] if job[3] == a}
    assert len(p["jobs"]) == 80 and set(map(tuple,p["jobs"])) == {(*key,"fogo") for key in keys}
    assert all((i < 64) == (job[1] >= 0) for i,job in enumerate(p["jobs"]))
    return p


def verify(i, path):
    p = validate()
    r = json.loads(path.read_text())
    assert r["job"] == p["jobs"][i] and r["row"] == i and r["version"] == 377
    model, order, seed, _ = r["job"]
    seq = p["orders"][order] if order >= 0 else p["mixed_order"]
    assert r["sequence"] == seq and r["device"] == 4 and r["split"] == "decision"
    assert r["profile"] == ("sketch_first" if seq[0] == "sketch" else "default")
    assert r["tick"] == (780 if order >= 0 else 750) and len(r["stages"]) == 4
    assert math.isfinite(r["elapsed"]) and r["elapsed"] > 0
    assert r["parameters"] == {"transformer":5495047, "cnn":11180103}[model]
    for j, stage in enumerate(r["stages"]):
        names = seq[:j+1] if order >= 0 else seq
        ep = 15 if order >= 0 else [1,5,10,15][j]
        assert stage["epoch"] == ep and stage["peak"] > 0
        assert stage["tick"] == (sum(units[n] for n in names)*15 if order >= 0 else 50*ep)
        assert stage["total"] == [counts[n] for n in names]
        assert all(type(h) is int and 0 <= h <= n for h,n in zip(stage["hits"],stage["total"],strict=True))
    assert len(r["history"]) == (4 if order >= 0 else 1)
    previous = None
    for j, item in enumerate(r["history"]):
        assert item["rates"] == p["rates"] and item["history_bytes"] > 0
        assert item["steps"] == (units[seq[j]]*15 if order >= 0 else 750)
        assert item["loaded"] == previous
        assert set(item["centers"]) == {"backbone", "head"}
        for field, info in item["centers"].items():
            assert info["tasks"] == list(range(j+1))
            assert info["centers"] > (previous[field]["centers"] if previous else 0)
        previous = item["centers"]
    return r
