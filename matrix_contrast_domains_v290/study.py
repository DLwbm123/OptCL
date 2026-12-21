"""Fixed-parameter domain stream, same data, only the optimizer changes."""
from pathlib import Path
import os
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.study import run, validate
from matrix_contrast_support_v289.optimizer import ContrastMetric


if __name__=="__main__":
    if os.getenv("JOB")=="run":
        run(here,int(os.environ["ROW"]),ContrastMetric)
    else:
        print(len(validate(here)["jobs"]), "declared runs")
