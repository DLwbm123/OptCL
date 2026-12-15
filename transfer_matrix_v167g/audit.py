"""Export only frozen-center counts from the upstream job log, never tensors."""
import csv
import json
from pathlib import Path
import re


def audit():
    cfg = json.loads(Path("lock.json").read_text())
    rows = []
    active = None
    for line in Path("train.log").read_text().splitlines():
        m = re.fullmatch(r"pair (\d+) (\d+)",line)
        if m:
            pair = tuple(map(int,m.groups()))
            if active is None:
                active = pair
                order,seed = active
                events = {k:[] for k in ("end0","load1","end1")}
            else:
                assert pair == active
        m = re.match(r"\[FOGO-PACS\] task ([01]) complete.*total_frozen=(\d+)",line)
        if m:
            events["end"+m[1]].append(int(m[2]))
        m = re.match(r"\[FOGO-PACS\] set_task\(1\) frozen_total=(\d+)",line)
        if m:
            events["load1"].append(int(m[1]))
        m = re.fullmatch(r"complete (\d+)",line)
        if m:
            assert int(m[1]) == order and active is not None
            active = None
            assert all(len(z)==2 for z in events.values())
            assert events["end0"] == events["load1"] and min(events["end0"])>0
            assert all(a<b for a,b in zip(events["load1"],events["end1"]))
            rows.append(dict(order=order,seed=seed,**{event+"_"+key:events[event][i]
                             for event in events for i,key in enumerate(("body","head"))}))
    assert [[r["order"],r["seed"]] for r in rows] == cfg["pairs"]
    with Path("results/memory.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("transfer verified",len(rows))


if __name__ == "__main__":
    audit()
