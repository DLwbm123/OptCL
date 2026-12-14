from pathlib import Path
import json
import runpy
import sys
import re
import torch

root=Path(__file__).resolve().parents[1]
base=root/"transfer_competition_v160"
sys.path.insert(0,str(base))
cfg=json.loads(Path("lock.json").read_text())
first=json.loads((base/"lock.json").read_text())
keys=("settings","gate","goals","steps","angles","block","axes","rank","power","allow_miss","delta_ce","reuse")
assert all(cfg[k]==first[k] for k in keys)
assert cfg["external"]==["fogo"] and not cfg["match_saved"]
orders,seeds=map(set,zip(*cfg["pairs"]))
assert len(orders)==len(seeds)==12
for f in root.glob("transfer_*/lock.json"):
    match=re.search(r"_v(\d+)([a-z]*)$",f.parent.name)
    if match is None or (int(match[1]),match[2])>(160,""):
        continue
    old=json.loads(f.read_text())
    for pair in (old.get("pairs",[]) if isinstance(old,dict) else []):
        if isinstance(pair,list) and len(pair)==2 and all(isinstance(x,int) for x in pair):
            assert pair[0] not in orders and pair[1] not in seeds
assert sorted(sum(cfg["lanes"],[]))==list(range(1,37))
print(runpy.run_path(str(base/"check.py"))["check"]("cuda" if torch.cuda.is_available() else "cpu"))
print("ready")
