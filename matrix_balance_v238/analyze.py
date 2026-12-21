"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,load,write
from matrix_split_v230.geometry import readout

if __name__ == "__main__":
    report(here)
    readout(here)
    out = here/"results"
    rows = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        for s in load(out/f"run-{i}.json")["stages"]:
            c = s["checks"]
            for j,z in enumerate(c["margins"]):
                assert min(z[4:])>=.999 and 0<min(z[:4])<=max(z[:4])<=1.779
                rows.append(dict(row=i,task=s["stage"],block=j,**dict(zip(c["margin_columns"],z,strict=True))))
    write(out,"margins",rows)
