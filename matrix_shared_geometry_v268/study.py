"""Use the unchanged current-only image trainer from v231."""
import os
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.study import run, validate
from matrix_shared_geometry_v268.optimizer import SharedMetric

if __name__=="__main__":
    if os.getenv("JOB")=="run":
        # A fresh optimizer is constructed at each boundary by the original adapter.
        # Retain only the optimizer's group factors across these constructions.
        make = SharedMetric.factory()
        run(here,int(os.environ["ROW"]),make)
    else:
        print(len(validate(here)["jobs"]), "declared runs")
