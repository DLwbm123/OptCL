"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import load,write
from matrix_split_v230.geometry import readout
import math

if __name__ == "__main__":
    report(here)
    readout(here)
    plan = load(here/"plan.json")
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    rows = []
    for i,task in enumerate(plan["jobs"]):
        run = load(here/"results"/f"run-{i}.json")
        if task==ref["job"]:
            assert run["stages"][0]["grid"]==ref["stages"][0]["grid"]
        for t,s in enumerate(run["stages"],1):
            c=s["checks"]
            assert len(c["stage_norm"])==22
            for j,line in enumerate(c["stage_norm"]):
                assert all(math.isfinite(x) and x>=0. for x in line)
                if t==1:
                    assert max(line)==0.
                    continue
                assert line[2]<=min(line[:2])<=max(line[:2])<=1420
                assert max(line[7:10])<1.e-3
                scale = max(1.e-20,line[5])
                ratio = abs(line[4]*plan["parameters"][i]["variance"]-line[5])/scale
                assert ratio<1.e-3
                values=dict(zip(c["stage_columns"],line,strict=True))
                rows.append(dict(row=i,task=t,block=j,**values,fill=(line[6]/scale)**.5,relative_gap=ratio))
    write(here/"results","radius",rows)
