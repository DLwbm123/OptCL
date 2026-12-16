"""Independent selection from previously registered development streams only."""
import csv
import json
from pathlib import Path

base=Path(__file__).resolve().parent
with (base.parent/"transfer_matrix_v169/results/selection-3.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if int(r["selected"])]
row,=rows
a=int(row["arm"])
answer=dict(frozen=True,arm=a,rule={2:"inside",4:"path",5:"joint"}[a],source="transfer_matrix_v169/results/selection-3.csv")
f=base/"selection.json"
if f.exists():
    assert json.loads(f.read_text())==answer
else:
    with f.open("x") as out:
        out.write(json.dumps(answer,indent=2)+"\n")
print(answer)
