"""Verify the coupled steps within the unchanged paired trajectory."""
from pathlib import Path
import math
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout


def records(r,prior):
    assert r["job"]==prior["job"] and r["recipe"]==prior["recipe"]
    assert r["stages"][0]["grid"]==prior["stages"][0]["grid"]
    seen,stats=[],[]
    active=set()
    for t,(x,y) in enumerate(zip(r["stages"],prior["stages"],strict=True),1):
        assert all(x[k]==y[k] for k in ("steps","epochs","lr","rates","draws","stored_groups"))
        c=x["checks"]
        assert c["context"]==[0.] and not c.get("dual")
        assert x["optimizer_history"]==y["optimizer_history"]+c["joint_bytes"]
        pending=set()
        size=0
        for raw in c["joint_signal"]:
            v=dict(zip(c["signal_fields"],raw,strict=True))
            assert all(math.isfinite(z) for z in raw)
            idx=v["index"]
            assert v["steps"]==x["steps"]
            tau=r["parameters"]["threshold"]
            good=(v["agreement"]>0. and v["matrix_mass"]>0. and v["vector_mass"]>0.
                  and v["matrix_sum"]<=tau*v["matrix_mass"]
                  and v["vector_sum"]<=tau*v["vector_mass"])
            assert good==bool(v["pass"])
            if good:
                pending.add(idx)
                size+=4*(c["prior_stats"][idx][1]+1)
            seen.append(dict(task=t,**v))
        assert size==c["joint_bytes"]
        assert set(d[0] for d in c["sphere"])==active
        for raw in c["sphere"]:
            d=dict(zip(c["sphere_fields"],raw,strict=True))
            assert all(math.isfinite(z) for z in raw)
            assert 0<=d["positive"]<=d["accepted"]<=d["valid"]<=d["steps"]==x["steps"]
            assert max(z for k,z in d.items() if k.startswith("peak"))<=r["parameters"]["match_tol"]+1.e-7
            stats.append(dict(task=t,**d))
        active=pending
    return seen,stats


if __name__=="__main__":
    scores=report(here)
    readout(here)
    out=here/"results"
    prior=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(out/"run-0.json")
    seen,rows=records(r,prior)
    if seen:
        write(out,"eligibility",seen)
    if rows:
        write(out,"sphere",rows)
    b=summary(prior,transitions(prior))
    write(out,"against_split",[{k:scores[0][k]-v for k,v in b.items()}])
