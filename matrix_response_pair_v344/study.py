"""Use the unchanged external training loop. Only the optimizer is different."""
import os
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.study import run,validate
from matrix_random_response_v343.optimizer import ResponseMetric


def check():
    cfg=validate(here)
    assert cfg["version"]==344 and cfg["rules"]==["adopt","probe"]
    assert cfg["jobs"]==[[1,3,0,73621,1]]*2
    first,last=cfg["parameters"]
    assert first==dict(last,adopt=True) and not last['adopt']
    assert first["probe_seed"]==409 and first["enabled"] and first["condition"]
    assert cfg["first_task_pair"]=={"1":0}


if __name__=="__main__":
    check()
    if os.getenv("JOB")=="run":
        run(here,int(os.environ["ROW"]),ResponseMetric)
    else:
        print("paired runs checked")
