"""Score both datasets with the original paired decisions, using only this stream here."""
from pathlib import Path
import importlib.util
import json

here = Path(__file__).resolve().parent
prior = here.parent/"matrix_trajectory_v226"
spec = importlib.util.spec_from_file_location("common_scoring",prior/"analyze.py")
readout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readout)


def analyze():
    load = lambda path: json.loads(path.read_text())
    a,b = (load(p/"plan.json") for p in (here,prior))
    assert a["reference"]==220 and a["algorithm"]==b["algorithm"] and a["rules"]==b["rules"]
    assert all(a[k]==b[k] for k in ("ap_gain","minimum_history_gain","mechanism_tolerance","tolerance"))
    return readout.analyze(here)


if __name__=="__main__":
    analyze()
