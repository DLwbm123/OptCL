"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import load,write


def translation(directory):
    p = load(directory/"plan.json")
    out = directory/"results"
    records = []
    for i,job in enumerate(p["jobs"]):
        row = load(out/f"run-{i}.json")
        for j,s in enumerate(row["stages"],1):
            c = s["checks"]
            assert len(c["translation"])==c["blocks"]
            for pos,values in enumerate(c["translation"]):
                z = dict(zip(c["translation_columns"],values,strict=True))
                assert 0<=z["strong"]<=s["steps"] and 0<=z["confidence_sum"]<=s["steps"]+.01
                records.append(dict(row=i,task=j,block=pos,**z))
    write(out,"translation",records)

if __name__=="__main__":
    report(here)
    readout(here)
    translation(here)
