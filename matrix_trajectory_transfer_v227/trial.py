"""A different training-file stream, identical optimizer and hyperparameters."""
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
parent = here.parent/"matrix_trajectory_v226"
sys.path.insert(0,str(parent))
from trial import run, operator

if __name__=="__main__":
    plan = json.loads((here/"plan.json").read_text())
    first = json.loads((parent/"plan.json").read_text())
    assert plan["reference"]==220 and plan["algorithm"]==first["algorithm"]
    assert plan["rules"]==first["rules"] and plan["start"]==first["start"]
    assert json.loads((parent/"checks.json").read_text())["analytic"]["path_ranks"]==[2,1]
    run(here,operator)
