"""Read full runs only. Repeated measurements from the same stream are not replicates."""
from pathlib import Path
import csv
import math
import json
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"response_optimizer"))
from statistics_tools import recalculate
refroot=root.parent/"cifar100_deploy_v112"/"results"


def read(path):
    return json.loads(path.read_text())


def measurements(out,cfg):
    assert read(out/"lock.json")==cfg and cfg["frozen"] and cfg["split"]=="development"
    assert cfg["pairs"]==read(refroot/"lock.json")["pairs"]
    assert {p.name for p in out.glob("??????-*.json")}=={f"{s}-dual.json" for _,s in cfg["pairs"]}
    records=[]
    for order,seed in cfg["pairs"]:
        filename=f"{seed}-dual.json"
        item,ref=read(out/filename),read(refroot/filename)
        assert item["seed"]==seed and item["order"]==order and item["split"]=="development"
        assert item["arm"]=="dual" and item["classes"]==ref["classes"]
        assert len(item["stages"])==10 and item["matrices"]==ref["matrices"]
        assert set(item["matrices"])=={"raw","linear","within"}
        for h,m in item["matrices"].items():
            stats=recalculate(m)
            for k,v in item["endpoints"][h].items():
                assert abs(v-stats[k])<1.e-8
        for i,stage in enumerate(item["stages"]):
            results=stage["checks"]
            assert len(results)==cfg["epochs"]==15
            assert cfg["steps"]==540
            for j,check in enumerate(results):
                assert {k:v for k,v in check.items() if k!="carry"}==ref["stages"][i]["checks"][j]
                if j==0:
                    assert "carry" not in check
                    continue
                assert len(check["carry"])==3
                for k,z in enumerate(check["carry"]):
                    assert all(math.isfinite(v) for v in z.values())
                    assert z["start_step"]==j*36 and z["horizon"]==36 and z["fraction"]==results[j-1]["a"][k]
                    assert z["rejected"]>=0 and 0.<=z["fraction"]<=1.
                    records.append(dict(order=order,seed=seed,task=i+1,boundary=j,block=k,**z))
    assert len(records)==3*10*14*3
    return records


def aggregate(records):
    def weighted(key):
        return math.fsum(e[key] for e in records)
    den=weighted("rejected")
    def fraction(key):
        return weighted(key)/max(den,1.e-30)
    transitions={}
    for r in records:
        key=r["seed"],r["task"],r["boundary"]
        transitions[key]=transitions.get(key,0.)+r["old"]
    return dict(blocks=len(records),boundaries=len(transitions),positive_boundaries=sum(s>0 for s in transitions.values()),
                old=fraction("old"),projected=fraction("projected"),reduction=fraction("old")-fraction("projected"),
                proposal=fraction("proposal"),fresh=fraction("proposal")-fraction("old"),
                old_positive=fraction("positive"),projected_positive=fraction("projected_positive"),
                old_limit=fraction("cap"),projected_limit=fraction("projected_cap"),
                positive_scaling=fraction("select_old"),cost_ratio=weighted("cost")/max(weighted("positive_cost"),1.e-30),
                full_ratio=weighted("cost")/max(weighted("full_cost"),1.e-30),
                max_work_error=max(e["error"] for e in records),max_ratio=max(e["max_ratio"] for e in records))


def numerical(z):
    small=1.e-5
    return (z["max_ratio"]<=1.+small and z["error"]<=small and
            z["old"]<=z["positive"]+1.e-12 and z["projected"]<=z["projected_positive"]+1.e-12 and
            z["positive"]<=(1.+small)*z["cap"]+1.e-12 and
            z["projected_positive"]<=(1.+small)*z["projected_cap"]+1.e-12 and
            z["cost"]<=(1.+small)*z["positive_cost"]+1.e-12 and
            z["positive_cost"]<=(1.+small)*z["full_cost"]+1.e-12)


def main():
    out=root/"results"
    cfg=read(root/"lock.json")
    rows=measurements(out,cfg)
    groups=[aggregate([r for r in rows if r["seed"]==seed]) for _,seed in cfg["pairs"]]
    parts=[aggregate([r for r in rows if r["block"]==k]) for k in range(3)]
    valid=all(numerical(r) for r in rows)
    triggered=[v["old"]>=cfg["minimum_fraction"] and v["reduction"]>=cfg["minimum_reduction"]
               and v["positive_boundaries"]>=cfg["positive_per_order"]
               and v["cost_ratio"]<=cfg["maximum_relative_energy"] for v in groups]
    z=dict(numerical=valid,by_order=groups,by_block=parts,total=aggregate(rows),
           triggers=triggered,qualifies=valid and all(triggered))
    with (out/"carry.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out/"decision.json").write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
    print(json.dumps(z["total"],indent=2))
    print("by order",triggered,"valid",valid,"qualified",z["qualifies"])


if __name__=="__main__":
    main()
