"""Use the original table format, now with all four optimizers per method."""
from pathlib import Path
import sys
import csv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from cifar100_combinations_v102.render import render

if __name__ == "__main__":
    dest = ROOT / "results"
    with (dest/"summary.csv").open(newline="") as f:
        records = [{k:v if k in ("cl","optimizer","head") else float(v)
                    for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(records)==16 and all(row["streams"]==6 for row in records)
    render(records, dest, ("Adam","Muon","FOGO","OptCL"))
