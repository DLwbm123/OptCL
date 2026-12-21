"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import write,load
import math

if __name__ == "__main__":
    report(here)
    rows = []
    main = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    run = load(here/"results"/"run-0.json")
    assert main["job"]==run["job"] and main["stages"][0]["grid"]==run["stages"][0]["grid"]
    for t,s in enumerate(run["stages"],1):
        c = s["checks"]
        assert len(c["consensus"])==22
        for j,line in enumerate(c["consensus"]):
            assert all(math.isfinite(z) and z>=0. for z in line)
            d = dict(zip(c["consensus_columns"],line,strict=True))
            assert d["even"]==716 and d["odd"]==704
            for side in ("left_","right_"):
                assert d[side+"confirmed"]<=d[side+"observed"]+1.e-4<=1.005
                assert d[side+"carried"]<=t+.005
                assert d[side+"peak"]<=d[side+"discarded"]+1.e-5
            rows.append(dict(task=t,block=j,**d))
    write(here/"results","consensus",rows)
