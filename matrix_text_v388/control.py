"""Keep failures in the original matching checks visible, alongside any technical recheck."""
import json
import math
from pathlib import Path
try:
    from .records import config, paired, verify
except ImportError:
    from records import config, paired, verify

base = Path(__file__).resolve().parent


def load_runs(p, prefix):
    cfg = config()
    items = []
    for i in range(len(cfg["jobs"])):
        rec = json.loads((p/"results"/f"{prefix}run-{i}.json").read_text())
        verify(cfg, i, rec)
        assert bool(rec.get("deterministic", False)) == bool(prefix)
        items.append(rec)
    return items


def assess(items):
    # Report each component even if the first assertion in paired() failed.
    first = items[0]
    metrics = {}
    for item in items[1:]:
        label = first["rule"] + "_" + item["rule"]
        assert all(first[k] == item[k] for k in
                   ("audit", "schedule", "seed", "trainable", "base_params", "matrices", "banks"))
        relative = [abs(x-y) / max(1e-30,abs(x),abs(y)) for x,y in
                    zip(first["initial"], item["initial"], strict=True)]
        checks = [math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6) for x,y in
                  zip(first["initial"], item["initial"], strict=True)]
        metrics[label] = dict(relative=relative, checks=checks)
    a,b = [r["stages"][0]["evaluations"][0] for r in items[1:]]
    mismatch = sum(x != y for x,y in zip(a["counts"], b["counts"], strict=True))
    ok = mismatch == 0 and all(all(m["checks"]) for m in metrics.values())
    try:
        paired(items)
    except AssertionError:
        assert not ok
    else:
        assert ok
    return dict(initial={d["rule"]: d["initial"] for d in items}, comparisons=metrics,
                first_task_mismatch=mismatch, first_task_scores=[a["mean"],b["mean"]], accepted=ok)


def eligible(p):
    out = json.loads((p/"results"/"numerics.json").read_text())
    a = out["deterministic"]
    assert len(a) == 3 and out["steps"] == 0 and out["data"] == 32
    assert all(x["relative_l2"] <= 1e-6 for x in a)
    for row in a[1:]:
        assert all(math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6) for x,y in
                   zip(a[0]["initial"], row["initial"], strict=True))
    orig = load_runs(p, "")
    assert not assess(orig)["accepted"]


def report():
    eligible(base)
    a, b = load_runs(base, ""), load_runs(base, "strict-")
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in ("audit","schedule","seed","trainable","base_params",
                                           "matrices","banks","backbone","lr","rule"))
    result = dict(original=assess(a), technical=assess(b))
    content = json.dumps(result, indent=2, allow_nan=False)
    (base/"results"/"pairing.json").write_text(content+"\n")
    print(content)
    return result


if __name__ == "__main__":
    report()
