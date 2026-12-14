"""Validate all six confirmations; no partial or order-weighted reading."""
from pathlib import Path
from statistics import mean,median,stdev
import csv
import sys
import json
import itertools

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"transfer_matrix_v163"))
from analyze import row,read
root=here/"results"


def validate(c):
    assert c["frozen"] and c["primary"]=="joint" and c["reference"]=="fine"
    assert len(c["pairs"])==6 and len(set(x[0] for x in c["pairs"]))==6
    assert {p.name for p in root.glob("pair-*.json")}=={f"pair-{o}.json" for o,_ in c["pairs"]}
    pairs=[]
    for o,s in c["pairs"]:
        p=read(root/f"pair-{o}.json")
        json.dumps(p,allow_nan=False)
        assert (p["order"],p["seed"],p["split"])==(o,s,"development")
        assert len(set(sum(p["classes"],[])))==20 and list(p["arms"])==c["arms"]
        assert p["first"]["steps"]==540 and len(p["first"]["score"])==1
        assert p["moment"]["count"]==96 and p["moment"]["bytes"]>0
        for name,arm in p["arms"].items():
            assert arm["steps"]==495 and len(arm["score"])==2 and arm["seconds"]>0
            for v in p["first"]["score"]+arm["score"]:
                assert 0<=v["seen"]<=v["within"]<=100 and 0<=v["cross"]<=100
            if name in ("joint","reverse"):
                d=arm["diagnostics"]
                assert d["count"]==9900 and d["max_ratio"]<=c["nu"]+1e-5
                assert d["progress_error"]<1e-4
                if name=="joint":
                    assert d["max_risk"]<=1e-8
                assert {(a["step"],a["index"]) for a in arm["audit"]}=={(i,j) for i in c["check_steps"] for j in (0,10,19)}
        pairs.append(p)
    return pairs


def main():
    c=read(here/"lock.json")
    pairs=validate(c)
    data=[]
    effects=[]
    for p in pairs:
        group={}
        for key,res in p["arms"].items():
            r=row(p["order"],p["seed"],key,p["first"],res)
            r["ratio"]=res.get("diagnostics",{}).get("mean_ratio",0.)
            group[key]=r
            data.append(r)
        for ref in ("fine","plain","reverse"):
            effects.append(dict(order=p["order"],seed=p["seed"],ref=ref,**{
                k:group["joint"][k]-group[ref][k] for k in
                ("old","new","avg","af","old_in","new_in","old_cross","new_cross","old_loss","new_loss")}))
    table=[]
    for arm in c["arms"]:
        d=[v for v in data if v["arm"]==arm]
        metrics={k:mean(r[k] for r in d) for k in d[0] if k not in ("order","seed","arm")}
        sd={k+"_sd":stdev(r[k] for r in d) for k in ("old","new","avg","af")}
        table.append(dict(arm=arm,**metrics,**sd))
    contrasts=[]
    for ref in ("fine","plain","reverse"):
        d=[e for e in effects if e["ref"]==ref]
        contrast=dict(ref=ref)
        for k in ("old","new","avg","af","old_in","new_in","old_cross","new_cross"):
            values=[v[k] for v in d]
            contrast[k]=mean(values)
            contrast[k+"_sd"]=stdev(values)
            contrast[k+"_wins"]=sum(x>1e-8 for x in values)
            # Sensitivity to omitting any single order. Descriptive, not a test.
            lo=[mean(v) for v in itertools.combinations(values,len(values)-1)]
            contrast[k+"_omit_min"]=min(lo)
            contrast[k+"_omit_max"]=max(lo)
        contrasts.append(contrast)
    delta=contrasts[0]
    rule=c["gate"]
    checks=dict(old=delta["old"]>=rule["old"]-1e-8,new=delta["new"]>=rule["new"]-1e-8,
                avg=delta["avg"]>rule["avg"]+1e-8,positive=delta["old_wins"]>=rule["win"])
    audit=[a for p in pairs for a in p["arms"]["joint"]["audit"]]
    status=dict(pairs=len(pairs),checks=checks,passed=all(checks.values()),
                ref=c["reference"],candidate=c["primary"],delta={k:delta[k] for k in ("old","new","avg","af","old_wins","avg_wins")},
                count=len(audit),seven=median(v["seven"] for v in audit),fifteen=median(v["fifteen"] for v in audit),
                cosine=mean(p["moment"]["cosine"] for p in pairs),seconds=mean(p["moment"]["total_seconds"] for p in pairs),
                progress_error=max(p["arms"]["joint"]["diagnostics"]["progress_error"] for p in pairs))
    for name,rows in dict(summary=table,streams=data,effects=effects,contrasts=contrasts).items():
        with (root/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    (root/"decision.json").write_text(json.dumps(status,allow_nan=False,indent=2)+"\n")
    print(status)


if __name__=="__main__":
    main()
