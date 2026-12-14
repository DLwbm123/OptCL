"""Validate all references, then use the prespecified paired analysis."""
from pathlib import Path
import json
import runpy

root=Path.cwd().parent
if __name__=="__main__":
    cfg=json.loads(Path("lock.json").read_text())
    paths=list(Path("references/results").glob("pair-*.json"))
    assert len(paths)==24
    for f in paths:
        r=json.loads(f.read_text())
        assert r["steps"]==[540,495] and min(r["book_bytes"])>0 and (r["fit"],r["held"])==(4200,300)
        assert r["rates"]==[[.00005,.00005,.000005]]*2 and r["arm"]=="fogo"
        assert r["kind"]!="language" and r["job"]==2*r["i"]
        assert [r["order"],r["seed"]]==cfg["pairs"][(r["i"]-1)//3]
    runpy.run_path(str(root/"transfer_path_v161b"/"analyze.py"),run_name="__main__")
    runpy.run_path("tradeoff.py",run_name="__main__")
