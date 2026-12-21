"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import write,load
from matrix_split_v230.geometry import readout
from matrix_trajectory_v228.fixed_groups import summary,transitions
from statistics import mean
import json

if __name__ == "__main__":
    report(here)
    readout(here)
    out = here/"results"
    runs = [load(out/f"run-{i}.json") for i in range(3)]
    primary = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    rows,stats = [],[]
    for main,control in ((primary,runs[0]),(runs[1],runs[2])):
        assert main["job"]==control["job"]
        seed = main["job"][3]
        assert main["stages"][0]["grid"]==control["stages"][0]["grid"]
        for t,(a,b) in enumerate(zip(main["stages"],control["stages"],strict=True),1):
            assert all(a[k]==b[k] for k in ("draws","stored_groups","lr","rates","epochs","steps"))
            q = b["checks"]["matching"]
            assert q["matched"]==(31240 if t>1 else 0)
            assert max(q["max_work"],q["max_length"])<1.e-3
            assert q["fallback"]<=q["matched"]*.01
            stats.append(dict(seed=seed,task=t,**q))
        x,y = (summary(r,transitions(r)) for r in (main,control))
        rows.append(dict(seed=seed,**{k:x[k]-y[k] for k in x}))
    write(out,"split_minus_matched",rows)
    write(out,"matching",stats)
    avg = {k:mean(q[k] for q in rows) for k in rows[0] if k!="seed"}
    ok = dict(both=all(q["AP"]>1.e-8 for q in rows),ap=avg["AP"]>=1.-1.e-8,
              old=avg["old"]>1.e-8,loss=avg["end_loss"]< -1.e-8,
              learn=avg["learn"]>=-1.-1.e-8,last=avg["last"]>=-1.-1.e-8)
    result = dict(split_minus_matched=avg,criteria=ok,passed=all(ok.values()))
    (out/"decision.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
