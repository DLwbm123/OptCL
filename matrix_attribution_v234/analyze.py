"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,load,write
from matrix_split_v230.geometry import readout
from matrix_trajectory_v228.fixed_groups import summary,transitions

if __name__ == "__main__":
    values = report(here)
    readout(here)
    root = here.parent/"matrix_split_v230"/"results"
    split = load(root/"run-0.json")
    primary = summary(split,transitions(split))
    effects,audit = [],[]
    for i,r in enumerate(values):
        run = load(here/"results"/f"run-{i}.json")
        assert run["job"]==split["job"] and run["stages"][0]["grid"]==split["stages"][0]["grid"]
        for t,(s,q) in enumerate(zip(run["stages"],split["stages"],strict=True)):
            assert all(s[k]==q[k] for k in ("draws","stored_groups","lr","rates","epochs","steps"))
            test = s["checks"]["length"]
            assert test["matched"]==(31240 if i==0 and t else 0)
            assert test["peak_error"]<=1.e-3
            audit.append(dict(rule=r["rule"],task=t+1,**test))
        effects.append(dict(control=r["rule"],**{k:primary[k]-r[k] for k in primary}))
    write(here/"results","length",audit)
    write(here/"results","split_minus",effects)
