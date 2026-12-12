import json
from pathlib import Path

folder = Path(__file__).resolve().parent
for arm in ("fogo","muon"):
    name = f"316100-{arm}.json"
    a = json.loads((folder.parent/"cifar100_reference_v36/results"/name).read_text())
    b = json.loads((folder/"results"/name).read_text())
    x,y = a["matrix"],b["matrices"]["raw"]
    print(arm,sum(r==q for i,j in zip(x,y) for r,q in zip(i,j)),"/55")
    assert x==y
    assert all(row["book_bytes"]==s["retained"] for row,s in zip(a["stages"],b["stages"]))
