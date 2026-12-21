"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,load,write
from matrix_error_v233.analyze import errors
from matrix_split_v230.geometry import readout

if __name__ == "__main__":
    report(here)
    readout(here)
    errors(here)
    rows = []
    plan = load(here/"plan.json")
    for i,cfg in enumerate(plan["parameters"]):
        run = load(here/"results"/f"run-{i}.json")
        for t,s in enumerate(run["stages"],1):
            c = s["checks"]
            for j,z in enumerate(c["ranks"]):
                age,left,right,allowance,a,b = z
                assert age==t and max(left,right)<=cfg["capacity"]
                if max(a,b)>allowance+1.e-10:
                    assert max(left,right)==cfg["capacity"]
                rows.append(dict(row=i,task=t,block=j,**dict(zip(c["rank_columns"],z,strict=True))))
    write(here/"results","ranks",rows)
