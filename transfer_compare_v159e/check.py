"""Replay the first fixed seed for each architecture before comparing independently trained references."""
import os
from train import setup,run_pair,read,record,root

if __name__=="__main__":
    lane=int(os.environ["LANE"])
    assert lane in (0,1,2)
    cfg,ref=setup()
    i=lane+1
    expected=read(root/cfg["reuse"]/"results"/f"pair-{i:02d}.json")
    got=run_pair(i,"adam",cfg,ref)
    for key in ("i","order","seed","kind","split"):
        assert got[key]==expected[key]
    assert got["initial"]==expected["initial"],"stage 1 mismatch"
    for name,s in got["panels"].items():
        for key,val in s.items():
            assert val==expected["arms"]["base"][name][key],(name,key)
    record(f"results/check-{lane}.json",dict(passed=True,**got))
    print("passed",lane,flush=True)
