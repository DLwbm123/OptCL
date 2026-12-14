"""Paired decision and planned contrasts, after all streams have finished."""
from pathlib import Path
from statistics import mean,median
import csv
import sys
import json

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"transfer_matrix_v163"))
from analyze import row,read
root=here/"results"


def validate(c):
    assert c["frozen"] and c["primary"]=="turn" and c["reference"]=="plain"
    assert read(root/"check.json")["gate"]=="pass"
    assert {p.name for p in root.glob('pair-*.json')}=={f'pair-{o}.json' for o,_ in c["pairs"]}
    pairs=[]
    for o,s in c["pairs"]:
        p=read(root/f"pair-{o}.json")
        json.dumps(p,allow_nan=False)
        assert (p["order"],p["seed"],p["split"])==(o,s,"development")
        assert len(set(sum(p["classes"],[])))==20
        assert list(p["arms"])==c["arms"]
        assert p["first"]["steps"]==540 and len(p["first"]["score"])==1
        assert p["moment"]["count"]==96 and p["boundary"]["bytes"]>0
        for label,arm in p["arms"].items():
            assert arm["steps"]==495 and len(arm["score"])==2 and arm["seconds"]>0
            for v in p["first"]["score"]+arm["score"]:
                assert 0<=v["seen"]<=v["within"]<=100 and 0<=v["cross"]<=100
            if label not in ("plain","fine"):
                diag=arm["diagnostics"]
                assert diag["count"]==9900 and diag["progress_error"]<1e-4
                assert diag["max_ratio"]<=c["nu"]+1e-5 and diag["max_risk"]<=1e-8
                assert {(a["step"],a["index"]) for a in arm["audit"]}=={(i,j) for i in c["check_steps"] for j in (0,10,19)}
        pairs.append(p)
    return pairs


def main():
    c=read(here/"lock.json")
    pairs=validate(c)
    data=[]
    audit=[]
    effects=[]
    for p in pairs:
        cols={}
        for label,arm in p["arms"].items():
            rec=row(p["order"],p["seed"],label,p["first"],arm)
            d=arm.get("diagnostics")
            rec.update(ratio=d["mean_ratio"] if d else 0,active=d["active"] if d else 0)
            cols[label]=rec
            data.append(rec)
            audit.extend(dict(order=p["order"],arm=label,**a) for a in arm["audit"])
        for i,j in [("turn","plain"),("reset","original"),("turn","reset"),("radius","plain"),
                    ("fine","plain"),("joint","turn"),("joint","fine"),("turn","radius"),("original","plain")]:
            effects.append(dict(order=p["order"],candidate=i,ref=j,
                                **{k:cols[i][k]-cols[j][k] for k in
                                   ("old","new","avg","af","old_in","new_in","old_cross","new_cross")}))
    metrics=[k for k in data[0] if k not in ("order","seed","arm")]
    table=[dict(arm=key,**{k:mean(r[k] for r in data if r["arm"]==key) for k in metrics})
           for key in c["arms"]]
    test=[r for r in effects if r["candidate"]=="turn" and r["ref"]=="plain"]
    delta={k:mean(v[k] for v in test) for k in ("old","new","avg","af","old_in","old_cross")}
    wins=sum(v["old"]>1.e-8 for v in test)
    rule=c["gate"]
    checks=dict(old=delta["old"]>=rule["old"]-1e-8,new=delta["new"]>=rule["new"]-1e-8,
                avg=delta["avg"]>rule["avg"]+1.e-8,positive=wins>=rule["win"])
    status=dict(pairs=len(test),delta=delta,positive=wins,checks=checks,passed=all(checks.values()),
                n=len(audit),probe=mean(p["boundary"]["probe_cosine"] for p in pairs),
                covariance=mean(p["moment"]["cosine"] for p in pairs),
                seconds=mean(p["moment"]["seconds"] for p in pairs))
    for degree in ["seven","fifteen"]:
        status[degree]=dict(median=median(v[degree] for v in audit),maximum=max(v[degree] for v in audit),
                            main_median=median(v[degree] for v in audit if v["arm"]=="turn"))
    (root/"decision.json").write_text(json.dumps(status,allow_nan=False,indent=2)+"\n")
    for name,rows in dict(summary=table,streams=data,effects=effects,audit=audit).items():
        with (root/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(status)


if __name__=="__main__":
    main()
