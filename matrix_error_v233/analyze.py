"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from statistics import median
from matrix_stream_v229.analyze import report,write,load
from matrix_split_v230.geometry import readout


def errors(directory):
    p = load(directory/"plan.json")
    out = directory/"results"
    lines,blocks = [],[]
    for i,job in enumerate(p["jobs"]):
        data = load(out/f"run-{i}.json")
        original = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
        assert data["job"]==original["job"]
        for s,base in zip(data["stages"][:2],original["stages"][:2],strict=True):
            assert s["grid"]==base["grid"] and s["stored_groups"]==base["stored_groups"]
        last = None
        opt = p["parameters"][i]
        for t,s in enumerate(data["stages"],1):
            c = s["checks"]
            weights = []
            current = []
            for j,row in enumerate(c["omitted"]):
                w,a,b,x,y = row
                assert all(v>=0. for v in row)
                assert w*(a+b)<=opt["budget"]+1.e-8
                assert w<=opt["penalty"]
                assert (a,b)==(last[j] if last is not None else (0.,0.))
                current.append((a+x,b+y))
                weights.append(w)
                blocks.append(dict(row=i,task=t,block=j,**dict(zip(c["omitted_columns"],row,strict=True))))
            last = current
            assert len(weights)==c["blocks"]
            vals = {agg+"_"+k:v for agg in ("means","peaks") for k,v in c[agg].items()}
            lines.append(dict(row=i,task=t,reduced=sum(w<opt["penalty"] for w in weights),
                              median=median(weights),minimum=min(weights),**vals))
    write(out,"bounds",lines)
    write(out,"omitted",blocks)

if __name__ == "__main__":
    report(here)
    readout(here)
    errors(here)
