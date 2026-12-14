from pathlib import Path
import json
import re
import runpy
import sys

root=Path(__file__).resolve().parents[1]
src=root/"transfer_backward_v161d"
sys.path.insert(0,str(src))


def verify(cfg):
    orders,seeds=map(set,zip(*cfg["pairs"]))
    assert len(orders)==len(seeds)==len(cfg["pairs"])==12
    ver=lambda m:(int(m.group(1)),m.group(2))
    number=ver(re.fullmatch(r"v(\d+)([a-z]*)",cfg["version"]))
    n=0
    for f in root.glob("transfer_*/lock.json"):
        m=re.search(r"_v(\d+)([a-z]*)$",f.parent.name)
        if not m or ver(m)>=number:
            continue
        pairs=json.loads(f.read_text()).get("pairs",[])
        if isinstance(pairs,list) and pairs and isinstance(pairs[0],list):
            assert orders.isdisjoint(a[0] for a in pairs),f
            assert seeds.isdisjoint(a[1] for a in pairs),f
            n+=1
    assert n>=5
    print("No shared order IDs or seeds with",n,"earlier lock files")


if __name__=="__main__":
    cfg=json.loads(Path("lock.json").read_text())
    verify(cfg)
    previous=json.loads((src/"lock.json").read_text())
    for key in ("cap_degrees","tilts","angles","allow_miss","delta_ce","steps","block","axes","rank","power"):
        assert cfg[key]==previous[key]
    for label,mode in cfg["plans"].items():
        assert previous["plans"][label]==mode and previous["goals"][label]==cfg["goals"][label]
    runpy.run_path(str(src/"check.py"),run_name="__main__")
