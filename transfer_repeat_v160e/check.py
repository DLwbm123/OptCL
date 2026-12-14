"""Verify novel paired streams, the original optimizer and directional instrumentation."""
import json
import re
import runpy
import sys
from pathlib import Path
import torch
from directions import policy


def check():
    root=Path(__file__).resolve().parents[1]
    base=root/"transfer_competition_v160"
    sys.path.insert(0,str(base))
    c=json.loads(Path("lock.json").read_text())
    prior=json.loads((root/c["match"]/"lock.json").read_text())
    for field in ("settings","steps","block","axes","rank","power","angles","max_updates","cap_degrees",
                  "reuse","shuffle","allow_miss","delta_ce","external"):
        assert c[field]==prior[field]
    assert c["gate"]["primary"]=="plain" and c["updates"]=={"two":2}
    for k in ("eps","positive_models","positive_orders","negative_tail_report_only"):
        assert c["gate"][k]==prior["gate"][k]
    for name,terms in c["goals"].items():
        assert terms==prior["goals"]["teacher" if name=="teacher" else "plain"]
        if name in ("teacher","fixed","two"):
            assert c["block_modes"][name]=="plain"
    orders,seeds=map(set,zip(*c["pairs"]))
    assert len(orders)==len(seeds)==len(c["pairs"])==12
    assert sorted(sum(c["lanes"],[]))==list(range(1,37))
    for f in root.glob("transfer_*/lock.json"):
        m=re.search(r"_v(\d+)([a-z]*)$",f.parent.name)
        if m is None or (int(m[1]),m[2])>=(160,"e"):
            continue
        data=json.loads(f.read_text())
        for p in data.get("pairs",[]) if isinstance(data,dict) else []:
            if isinstance(p,list) and len(p)==2 and all(isinstance(x,int) for x in p):
                assert p[0] not in orders and p[1] not in seeds
    device="cuda" if torch.cuda.is_available() else "cpu"
    print(runpy.run_path(str(base/"check.py"))["check"](device))
    from orbit import common
    original=torch.tensor([[[0.,1.],[-1.,0.]]],device=device,dtype=torch.float64)
    apply=policy()
    for name in ("fixed","plain"):
        for j,g in enumerate((original,-original)):
            terms={"a":g,"b":g}
            k,proof=common(terms)
            chosen,stamp,meta=apply(name,j,k,proof,{},terms)
            assert stamp["lower"]>0
            if j:
                assert meta["first_minimum"]<-.99 and meta["initial_cosine"]<-.99
                assert (meta["applied_minimum"]<0)==(name=="fixed")
                torch.testing.assert_close(chosen,-k if name=="fixed" else k)
    if device=="cuda":
        entry=runpy.run_path("train.py")
        assert entry["paired"]["study"]["source"]["read"]("lock.json")==c
    print("new pairs and directional controls verified")


if __name__=="__main__":
    check()
