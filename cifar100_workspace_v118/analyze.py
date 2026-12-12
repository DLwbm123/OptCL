"""Compare the peak of real independent runs. Never use twin-check peak as streamed cost."""
from pathlib import Path
from statistics import median
import csv
import json
import math
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"response_optimizer"))
from statistics_tools import collect,write_tables


def get(path):
    return json.loads(path.read_text())


def checks(item):
    return [[{k:v for k,v in c.items() if k not in ("handoff","undo")} for c in stage["checks"]]
            for stage in item["stages"]]


def assess(folder,cfg):
    rows=[]
    twins=0
    equal=0
    for order,seed in cfg["pairs"]:
        runs={arm:get(folder/f"{seed}-{arm}.json") for arm in cfg["arms"]}
        ref=runs["selected"]
        groups=np.random.default_rng(order).permutation(100).reshape(10,10).tolist()
        for arm,r in runs.items():
            assert r["classes"]==groups and r["split"]=="development"
            assert checks(r)==checks(ref)
            assert all(len(v)==15 for v in checks(r))
            stages=r["stages"]
            assert stages[0]["standby"]==0
            handoffs=[s["checks"][-1]["handoff"] for s in stages[1:]]
            backup=max(s["standby"] for s in stages[:-1])
            assert all(s["standby"]==backup for s in stages[1:])
            assert backup==(44726568 if arm=="dual" else cfg["expected_bytes"])
            spent=sum(h["seconds"] for h in handoffs)
            enc=0.
            if arm!="dual":
                assert r["matrices"]==ref["matrices"]
                if arm=="tiled":
                    equal+=sum(len(group) for mat in r["matrices"].values() for group in mat)
                for s,base in zip(stages[1:],ref["stages"][1:]):
                    b=base["checks"][-1]["undo"]
                    u=s["checks"][-1]["undo"]
                    assert u["restored"] and u["settled"] and u["n"]==cfg["backbone"]
                    assert u["bytes"]+20520==backup
                    for k in ("one","distortion","best_gain","energy"):
                        assert math.isclose(u[k],b[k],rel_tol=1.e-8,abs_tol=1.e-12)
                    enc+=u["encode_seconds"]
                    if arm=="trace":
                        assert u["twin"]
                        twins+=1
            peak=max(s["peak"] for s in stages)
            rev=max(h["peak"] for h in handoffs)
            rows.append(dict(order=order,seed=seed,arm=arm,backup=backup,
                             total=max(s["standby"]+s["readout_one"]+s["retained"] for s in stages[:-1]),
                             train=sum(s["train"] for s in stages),encode=enc if arm!="dual" else None,
                             decode=spent,seconds=sum(s["train"] for s in stages)+spent,train_peak=peak,
                             decode_peak=rev,decode_extra=max(h["peak"]-h["entry"] for h in handoffs),
                             full_peak=max(peak,rev)))
    assert twins==9*len(cfg["pairs"]) and equal==165*len(cfg["pairs"])
    return rows,twins,equal


def main():
    folder=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(folder/"lock.json")
    assert {p.name for p in folder.glob("??????-*.json")}=={
        f"{s}-{a}.json" for _,s in cfg["pairs"] for a in cfg["arms"]}
    metrics,costs=collect(folder,cfg["pairs"],cfg["arms"],transports=cfg["transports"])
    rows,twins,equal=assess(folder,cfg)
    contrasts=[("tiled/"+h,"selected/"+h,("acc","aaa","last")) for h in ("within","raw")]
    write_tables(folder,cfg["pairs"],metrics,costs,contrasts,"同一临时部署映射的实现复核")
    with (folder/"cost.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary={}
    for arm in cfg["arms"]:
        items=[r for r in rows if r["arm"]==arm]
        d={k:max(r[k] for r in items) for k in ("backup","total","train_peak","decode_peak","decode_extra","full_peak")}
        for k in ("seconds","train","encode","decode"):
            d[k]=median(r[k] for r in items) if items[0][k] is not None else None
        summary[arm]=d
    new,orig,full=[summary[k] for k in ("tiled","selected","dual")]
    ratio=new["seconds"]/orig["seconds"]
    saving=1.-new["full_peak"]/orig["full_peak"]
    diff=(new["full_peak"]-full["full_peak"])/2**20
    qualifies=saving>=.25 and diff<=32 and ratio<=1.15
    decision=dict(verified_transitions=twins,matching_cells=equal,peak_saving=saving,extra_mib_over_full=diff,
                  time_ratio=ratio,qualifies=qualifies,summary=summary)
    (folder/"decision.json").write_text(json.dumps(decision,allow_nan=False,indent=2)+"\n")
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    main()
