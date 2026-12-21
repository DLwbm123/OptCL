"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import load,write
from matrix_split_v230.geometry import readout
from matrix_trajectory_v228.fixed_groups import summary,transitions
from statistics import mean
import math

if __name__ == "__main__":
    scores = report(here)
    readout(here)
    out = here/"results"
    prior = here.parent/"matrix_direction_v243/results"
    a = load(here.parent/"matrix_split_v230/results/run-0.json")
    main = [a,load(prior/"run-1.json")]
    both = [load(prior/f"run-{i}.json") for i in (0,2)]
    records,differences = [],[]
    for i,scores_i in enumerate(scores):
        r = load(out/f"run-{i}.json")
        for n,b in (("split",main[i]),("both",both[i])):
            assert r["job"]==b["job"] and r["recipe"]==b["recipe"]
            assert r["stages"][0]["grid"]==b["stages"][0]["grid"]
            assert all(s[k]==t[k] for s,t in zip(r["stages"],b["stages"],strict=True)
                       for k in ("draws","stored_groups","lr","rates","steps","epochs"))
            y = summary(b,transitions(b))
            differences.append(dict(seed=scores_i["seed"],against=n,**{k:scores_i[k]-y[k] for k in y}))
        for j,s in enumerate(r["stages"],1):
            c = s["checks"]
            assert len(c.get("center",[]))==(22 if j>1 else 0)
            for k,line in enumerate(c.get("center",[])):
                a = dict(zip(c["center_fields"],line,strict=True))
                assert all(math.isfinite(z) for z in line) and a["count"]==1420
                assert 0.<=a["fallback"]<=1420. and max(line[5:])<.001
                records.append(dict(row=i,task=j,index=k,**a))
    write(out,"against_endpoints",differences)
    write(out,"centers",records)
    for name in ("split","both"):
        s = [x for x in differences if x["against"]==name]
        print("against",name,{k:round(mean(x[k] for x in s),4)
                              for k in ("AP","old","AF","learn","last","end_loss")})
