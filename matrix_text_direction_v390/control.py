"""Verify the independently registered six-seed result before running any control."""
from statistics import mean
try:
    from .records import source, reference
except ImportError:
    from records import source, reference


def values(x):
    stages = x["stages"]
    final = [e["mean"] for e in stages[-1]["evaluations"]]
    first = [s["evaluations"][j]["mean"] for j,s in enumerate(stages)]
    return mean(final), mean(final[:-1]), mean(first[:-1])-mean(final[:-1])


def eligible(here):
    cfg = source.config()
    runs = {(s,r):reference(s,r) for s,r in cfg["jobs"]}
    assert len(runs) == 14
    source.paired(list(runs.values()))
    changes = []
    for s in cfg["seeds"]:
        x, y = [values(runs[s,rule]) for rule in ("response","adamw")]
        changes.append([a-b for a,b in zip(x,y,strict=True)])
    ap, old, drop = map(mean, zip(*changes))
    assert ap>=1 and sum(d[0]>0 for d in changes)>=5 and old>0 and drop<0
    print("replication passed",ap,old,drop,flush=True)
