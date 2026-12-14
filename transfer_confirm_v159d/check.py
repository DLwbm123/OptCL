"""Disallow any change to the optimizer, training or gate thresholds during replication."""
from pathlib import Path
import json
import runpy
import sys

root=Path(__file__).resolve().parent
previous=root.parent/"transfer_joint_v159c"


def compare():
    here,old=[json.loads((p/"lock.json").read_text()) for p in (root,previous)]
    changed={k for k in here.keys()|old.keys() if old.get(k)!=here.get(k)}
    assert changed=={"pairs","cohorts","lanes","gate"}
    assert {k for k in here["gate"].keys()|old["gate"].keys() if here["gate"].get(k)!=old["gate"].get(k)}=={"primary","controls"}
    assert here["gate"]["primary"]=="joint_net"
    for d in (here,old):
        assert set(d["gate"]["controls"]+[d["gate"]["primary"]])==set(d["arms"][d["source_arms"]:])
    assert list(range(1,37))==sorted(i for lane in here["lanes"] for i in lane)
    assert [x for part in here["cohorts"].values() for x in part]==[x for x,y in here["pairs"]]
    assert len(here["cohorts"])==4 and all(len(v)==3 for v in here["cohorts"].values())
    all_pairs=list(here["pairs"])
    for folder in (previous,root.parent/"transfer_boundary_v159",root.parent/"transfer_signed_v159b"):
        all_pairs.extend(json.loads((folder/"lock.json").read_text())["pairs"])
    assert len(set(x for x,y in all_pairs))==len(set(y for x,y in all_pairs))==30
    print("locked 12 new pairs, identical method, budget and thresholds",flush=True)


if __name__=="__main__":
    compare()
    sys.path.insert(0,str(previous))
    runpy.run_path(str(previous/"check.py"),run_name="__main__")
