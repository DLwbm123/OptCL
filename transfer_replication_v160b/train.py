"""Reuse the locked candidate and pair it to new visual reference trajectories."""
from pathlib import Path
import sys
import gc
import runpy
import torch

root=Path(__file__).resolve().parents[1]
base=root/"transfer_competition_v160"
sys.path.insert(0,str(base))
study=runpy.run_path(str(base/"train.py"))
source=study["source"]
external=runpy.run_path(str(root/"transfer_compare_v159e"/"train.py"))
read=source["read"]
reference=None


def compare(i,cfg):
    global reference
    e=read(root/"transfer_compare_v159e"/"lock.json")
    ref=read(root/"transfer_spectrum_v134"/"lock.json")
    assert cfg["settings"]==e["settings"] and cfg["steps"]==e["steps"]
    assert e["lr"]==ref["lr"] and e["reference"]==ref["commit"]
    assert cfg["external"]==["fogo"]
    e["pairs"]=cfg["pairs"]
    path=Path("references/results")
    path.mkdir(exist_ok=True,parents=True)
    target=path/f"pair-{2*i:02d}.json"
    if target.exists():
        r=read(target)
        assert r["i"]==i and r["arm"]=="fogo" and [r["order"],r["seed"]]==cfg["pairs"][(i-1)//3]
        return
    if reference is None:
        # The frozen v16 factory imports its own top-level module with this name.
        # The candidate retains its already-bound module through its globals.
        assert sys.modules["memory"] is study["memory"]
        sys.modules.pop("memory")
        reference=external["prior"].load(deterministic=True)
        assert hasattr(sys.modules["memory"],"FunctionalMemory")
        assert study["memory"] is not sys.modules["memory"]
    r=external["run_pair"](i,"fogo",e,reference)
    assert min(r["book_bytes"])>0 and r["steps"]==[540,495] and (r["fit"],r["held"])==(4200,300)
    assert r["rates"]==[[.00005,.00005,.000005]]*2
    r["job"]=2*i
    source["record"](str(target),r)
    print("paired",i,round(r["seconds"],1),flush=True)


def run(i,cfg):
    if (i-1)%3<2:
        compare(i,cfg)
        gc.collect()
        torch.cuda.empty_cache()
    return study["run"](i,cfg)


if __name__=="__main__":
    source["execute"](run)
