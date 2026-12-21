"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_split_v230.geometry import readout
from matrix_interval_v271.optimizer import envelope
import math

if __name__ == "__main__":
    report(here)
    readout(here)
    out = here/"results"
    cur = load(out/"run-0.json")
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    assert cur["job"]==ref["job"] and cur["recipe"]==ref["recipe"]
    for s,r in zip(cur["stages"][:2],ref["stages"][:2],strict=True):
        assert s["grid"]==r["grid"]
    rows,totals = [],[]
    prev = [(0.,0.)]*22
    for t,(s,r) in enumerate(zip(cur["stages"],ref["stages"],strict=True),1):
        c = s["checks"]
        assert len(c["interval"])==22 and s["optimizer_history"]==r["optimizer_history"]
        local = []
        for i,a in enumerate(c["interval"]):
            v = dict(zip(c["interval_fields"],a,strict=True))
            assert all(math.isfinite(x) for x in a)
            assert prev[i]==tuple(a[:2]) and min(a[2:4])>=0.
            prev[i] = (a[0]+a[2],a[1]+a[3])
            b,alpha = envelope(cur["parameters"]["penalty"],*a[:2])
            assert v["lower"]==b and v["alpha"]==alpha and v["count"]==1420
            assert v["max_bound"]<=.501
            assert max(v[k] for k in ("max_rounding","max_uphill","max_local"))<.001
            assert 1420*(1.-.5*alpha)-.1<=v["factor_sum"]<=1420.1
            assert 0.<=v["shortened"]<=1420.
            if t<=2:
                assert v["shortened"]==0. and alpha==0.
            rows.append(dict(task=t,index=i,**v))
            local.append(v)
        total = lambda k: sum(x[k] for x in local)
        mean = lambda k: total(k)/total("count")
        totals.append(dict(task=t,rate=mean("shortened"),factor=mean("factor_sum"),
                           retained=total("actual_work")/total("base_work"),
                           mean_bound=mean("bound_sum"),original=mean("unscaled_sum"),
                           center=mean("center_sum"),**{k:max(x[k] for x in local)
                           for k in c["interval_fields"][-4:]}))
    write(out,"interval",rows)
    write(out,"summary",totals)
