"""Use the unchanged current-only image trainer from v231."""
import os
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.study import run, validate
from matrix_orthogonal_common_v301.optimizer import ResidualGauge

if __name__=="__main__":
    if os.getenv("JOB")=="run":
        run(here,int(os.environ["ROW"]),ResidualGauge.factory())
    else:
        print(len(validate(here)["jobs"]), "declared runs")
