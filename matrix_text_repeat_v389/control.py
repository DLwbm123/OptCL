"""Require an accepted independent numerical check and the original replication signal."""
from pathlib import Path
from statistics import mean
from matrix_text_v388 import control


def eligible(here):
    parent = Path(here).parent / "matrix_text_v388"
    control.eligible(parent)
    items = control.load_runs(parent, "strict-")
    assert control.assess(items)["accepted"]
    score = {r["rule"]: mean(e["mean"] for e in r["stages"][-1]["evaluations"]) for r in items}
    assert score["response"] - score["adamw"] >= 1.0
    print("source accepted", score, flush=True)
