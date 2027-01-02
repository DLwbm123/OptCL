"""Validate the fixed external-method adapters and all three control trajectories."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.records import load, cells, archived, parents, roles, sizes
from matrix_stream_v382 import records as earlier

here=Path(__file__).resolve().parent
out=here/"results"
arms=("spin","stable","muon")


def validate():
    q=earlier.validate()
    p=load(here/"plan.json")
    for k in ("source","orders","datasets","seeds","frozen","device","lr","model",
              "memory_fraction","resolution","epochs","batch_size","gain","cap_bytes"):
        assert p[k]==q[k],k
    assert p["version"]==383 and p["max_seconds"]==32400
    assert p["stable_revision"]=="764886a56334d0287f759a16e8de9f6b55bd49b0"
    assert p["stable"]==dict(drift_budget_sq="auto",violation_memory=True,
                            dual_lr=.03,deadzone=.05,lambda_init=1.,weight_decay=0.)
    assert p["spin"]==dict(alpha=.05,beta=.05) and p["spin_reference"]=="2610.27835v1"
    assert p["original_rows"]==[3*k+j for k in q["original_rows"] for j in range(3)]
    assert p["jobs"]==[[d,o,s,arms[(q["original_rows"][i]+j)%3]] for i,(d,o,s,_) in enumerate(q["jobs"]) for j in range(3)]
    return p


def prerequisite():
    return earlier.prerequisite()


def verify(i,path,p=None):
    p=p or validate()
    d,o,s,a=p["jobs"][i]
    r=load(path)
    assert r["version"]==383 and r["row"]==i
    cells(r,d,o,s,a)
    z=r["stages"]
    for j,t in enumerate(z):
        assert t["rates"]==([.0005,.00005] if a=="muon" else [.00005])
        assert t["head_group"]==int(a=="muon")
        if a=="spin":
            assert r["profile"]=="stability" and t["training_forwards"]==t["end_step"]
            assert t["eval_forwards"]>0
        if a=="stable":
            assert r["profile"]=="auto" and t["task_index"]==j and t["calibration"]==(j==0)
            assert t["calibration_steps"]==z[0]["steps"] and t["violation_memory"]
            assert 0<=t["dual_lambda"]<=100 and t["drift_budget_sq"]>0 and t["drift_sq"]>=0
            assert all(math.isfinite(t[k]) for k in ("dual_lambda","drift_budget_sq","drift_sq"))
            if j>0:
                assert t["drift_budget_sq"]==z[1]["drift_budget_sq"]
        if a=="muon":
            assert r["profile"]=="upstream" and 0<t["matrices"]<62
            assert t["matrices"]+t["aux"]==62 and t["momentum"]==.95 and t["betas"]==[.9,.95]
    # No stochastic optimizer operations precede the first gradient in these arms.
    ref=archived(d,o,s,"continuous")[0]
    assert math.isclose(z[0]["first_norm"],ref["stages"][0]["first_norm"],rel_tol=1.e-6,abs_tol=1.e-7)
    if d=="Office-Home":
        assert math.isclose(z[0]["head_norm"],ref["stages"][0]["head_norm"],rel_tol=1.e-6,abs_tol=1.e-7)
    return r
