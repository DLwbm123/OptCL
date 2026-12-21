"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_split_v230.geometry import readout
import math

if __name__ == "__main__":
    report(here)
    readout(here)
    out=here/"results"
    r=load(out/"run-0.json")
    base=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    assert r["job"]==base["job"] and r["stages"][0]["grid"]==base["stages"][0]["grid"]
    rows=[]
    for t,(s,ref) in enumerate(zip(r["stages"],base["stages"],strict=True),1):
        c=s["checks"]
        assert c["context"]==[0.] and s["optimizer_history"]==ref["optimizer_history"]
        assert len(c["signed"])==len(c["prior_stats"])==len(c["masses"])==22
        for i,(line,old,mass) in enumerate(zip(c["signed"],c["prior_stats"],c["masses"],strict=True)):
            d=dict(zip(c["signed_fields"],line,strict=True))
            assert d["index"]==i and all(math.isfinite(x) and x>=0. for x in line)
            assert d["left_selected"]==old[4] and d["right_selected"]==old[5]
            assert abs(mass[1]-.5*(old[4]+old[5]))<1.e-7
            for side in ("left","right"):
                pos,neg,sel=[d[side+"_"+k] for k in ("positive","negative","selected")]
                assert d["base_"+side]<=sel+1.e-6<=pos+2.e-6
                assert pos+neg<1.00001 and d[side+"_residual"]<1.e-6
                assert abs((pos-neg)-old[7])<1.e-6
            rows.append(dict(task=t,rows=old[0],cols=old[1],**d))
    write(out,"support",rows)
