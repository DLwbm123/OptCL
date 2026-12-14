"""Read the completed six-order external study against locked v165 trajectories."""
import json
from pathlib import Path
import csv
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"transfer_matrix_v163"))
from analyze import read,row
root=here/"results"


def validate(c):
    prior=here.parent/c["parent"]
    assert c["frozen"] and c["split"]=="development"
    assert c["pairs"]==read(prior/"lock.json")["pairs"]
    assert len(c["pairs"])==6
    assert {p.name for p in root.glob("pair-*.json")}=={f"pair-{o}.json" for o,_ in c["pairs"]}
    pairs=[]
    for order,seed in c["pairs"]:
        name=f"pair-{order}.json"
        p=read(root/name)
        v=read(prior/"results"/name)
        assert all(t["order"]==order and t["seed"]==seed and t["split"]=="development" for t in [p,v])
        assert p["classes"]==v["classes"] and len(set(sum(p["classes"],[])))==20
        assert list(p["external"])==c["external"]
        inputs=dict(joint=[v["first"],v["arms"]["joint"]],**p["external"])
        json.dumps(inputs,allow_nan=False)
        for a,b in inputs.values():
            assert [a["steps"],b["steps"]]==[540,495]
            assert len(a["score"])==1 and len(b["score"])==2
            assert a["seconds"]>0 and b["seconds"]>0
            for q in a["score"]+b["score"]:
                assert 0<=q["seen"]<=q["within"]<=100 and 0<=q["cross"]<=100
        pairs.append((order,seed,inputs))
    return pairs


def main():
    c=read(here/"lock.json")
    pairs=validate(c)
    data=[]
    effects=[]
    for o,s,inputs in pairs:
        group={}
        for arm,stream in inputs.items():
            r=row(o,s,arm,*stream)
            for k in ("old","new"):
                r[k+"_lost"]=r[k+"_in"]-r[k]
                assert -1e-7<=r[k+"_lost"]<=r[k+"_cross"]+1e-7
            group[arm]=r
            data.append(r)
        for ref in c["external"]:
            diff={k:group["joint"][k]-group[ref][k] for k in ["t1","old","new","af","avg",
                                                            "old_in","new_in","old_cross","new_cross",
                                                            "old_lost","new_lost"]}
            assert abs(diff["af"]-(diff["t1"]-diff["old"]))<1.e-7
            effects.append(dict(order=o,seed=s,ref=ref,**diff))
    summary=[]
    for arm in ["joint"]+c["external"]:
        rows=[r for r in data if r["arm"]==arm]
        averages={k:mean(v[k] for v in rows) for k in rows[0] if k not in ["order","seed","arm"]}
        sd={k+"_sd":stdev(v[k] for v in rows) for k in ["t1","old","new","avg","af"]}
        summary.append(dict(arm=arm,**averages,**sd))
    table=[]
    for ref in c["external"]:
        rows=[v for v in effects if v["ref"]==ref]
        values={k:mean(v[k] for v in rows) for k in rows[0] if k not in ["order","seed","ref"]}
        sd={k+"_sd":stdev(v[k] for v in rows) for k in ["t1","old","new","avg","af"]}
        wins={k+"_better":sum((-1 if k=="af" else 1)*v[k]>1.e-8 for v in rows) for k in ["old","new","avg","af"]}
        table.append(dict(ref=ref,**values,**sd,**wins))
    for name,items in dict(summary=summary,streams=data,effects=effects,contrasts=table).items():
        with (root/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=items[0],lineterminator="\n")
            w.writeheader()
            w.writerows(items)
    for rec in summary+table:
        print({k:round(v,4) if isinstance(v,float) else v for k,v in rec.items() if not k.endswith('_sd')})


if __name__=="__main__":
    main()
