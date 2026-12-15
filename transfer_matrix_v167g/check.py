"""Check analytical rules, disjoint pairs, and the original reference settings."""
import json
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent.parent
cfg = json.loads(Path("lock.json").read_text())
records = {}
assert cfg["fresh_pairs"] and cfg["frozen"] and cfg["reference"]=="fogo"
assert len(cfg["pairs"])==24 and cfg["secondary"]==["muon","adam"]
for p in [root/"transfer_matrix_v166g",root/"transfer_matrix_v166i",root/"transfer_matrix_v166j"]:
    c = json.loads((p/"lock.json").read_text())
    for key in ("split","dataset","steps","epochs","batch","clip","gate","bootstrap"):
        assert c[key]==cfg[key]
    for a,b in zip(zip(*c["pairs"]),zip(*cfg["pairs"])):
        assert set(a).isdisjoint(b)
    if "rates" in c:
        assert c["rates"]==cfg["rates"] and c["upstream"]==cfg["upstream"]
    if "adam_rate" in c:
        assert c["adam_rate"]==cfg["adam_rate"]
file = Path("results/check.json")
for name in cfg["checks"]:
    folder = root/name
    c = json.loads((folder/"lock.json").read_text())
    for key in ("rank","rate","gamma","nu","rho","omega_seed","random_seed",
                "lambda","cap","window","current_seed","weak","relax","trace_seed","velocity_seed","sign_seed","extra_seed"):
        if key in c:
            assert cfg[key]==c[key],key
    sys.path.insert(0,str(folder))
    runpy.run_path(str(folder/"check.py"),run_name="__main__")
    records[name] = json.loads(file.read_text())
    assert records[name]["gate"]=="pass"
file.write_text(json.dumps(dict(gate="pass",checks=records),indent=2)+"\n")
