"""Repeat all Transformer pairs in v333, with a fixed realized-step target."""
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domain_directions_v333 import study as original
from matrix_domain_writeback_v345.optimizer import RealizedMetric


def validate():
    p=original.read(here/"plan.json")
    old=original.read(here.parent/"matrix_domain_directions_v333"/"plan.json")
    assert all(p[k]==v for k,v in old.items() if k not in
               {"version","rules","devices","jobs","max_seconds","planned_bytes"})
    keep=[j for j,r in enumerate(old["jobs"]) if r[1]==1]
    for key in ("jobs","rules","devices"):
        assert p[key]==[old[key][j] for j in keep] and len(p[key])==48
    assert p["max_error"]==.001 and p["max_replacement"]==.01 and p["frozen"] and __debug__
    return p


if __name__=="__main__":
    p=validate()
    if os.getenv("JOB")=="run":
        original.here=here
        original.DirectionMetric=RealizedMetric
        original.run(p,int(os.environ['ROW']))
    else:
        print(len(p['jobs']),"paired trajectories")
