"""Verify exact replay of official group counts. Never replace the original metric."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"matrix_reliability_v201"/"results"


def analyze():
    old=json.loads((prev/"run-1.json").read_text())
    new=json.loads((out/"run-0.json").read_text())
    assert all(old[k]==new[k] for k in ("job","rule","info"))
    assert len(new["stages"])==10
    for a,b in zip(old["stages"],new["stages"],strict=True):
        assert all(a[k]==b[k] for k in ("steps","lr","all","within"))
        if a["stage"]>1:
            assert a["af"]==b["af"]
        else:
            assert "af" not in a and "af" not in b
    z=new["stages"][-1]["readout"]["counts"]
    base=old["stages"][-1]
    results=base["readout"]["scores"]["heldout"]
    assert z["group_gpu"]==[round(q*500) for q in base["all"]]
    assert sum(z["merged_cpu"][:9])==round(results[0]["acc"]*4500)
    assert z["merged_cpu"][-1]==round(results[-1]["acc"]*500)
    assert sum(z["group_gpu"][:9])-sum(z["merged_cpu"][:9])==1
    assert z["largest_gap_changed"]<=2*z["changed_delta_max"]+1.e-7
    result=dict(reproduced_stages=10,**z)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    analyze()
