"""Validate complete paired runs before exposing any performance scores."""
import csv
from pathlib import Path
import json
import math
from statistics import mean,median,stdev

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"


def read(p):
    return json.loads(p.read_text())


def validate(root, cfg):
    assert cfg["frozen"] and cfg["split"]=="development"
    assert read(root/"check.json")["gate"]=="pass"
    assert {p.name for p in root.glob("pair-*.json")}=={f"pair-{o}.json" for o,_ in cfg["pairs"]}
    results=[]
    for order,seed in cfg["pairs"]:
        r=read(root/f"pair-{order}.json")
        assert (r["order"],r["seed"],r["split"])==(order,seed,"development")
        assert len(r["classes"])==2 and all(len(s)==10 for s in r["classes"])
        assert len(set(sum(r["classes"],[])))==20
        assert list(r["arms"])==cfg["arms"] and list(r["external"])==cfg["external"]
        assert r["boundary"]["bytes"]>0
        for pair in [[r["first"],s] for s in r["arms"].values()]+list(r["external"].values()):
            assert [s["steps"] for s in pair]==cfg["steps"]
            for i,rec in enumerate(pair):
                assert rec["seconds"]>0 and rec["ms"]>0 and len(rec["score"])==i+1
                for v in rec["score"]:
                    assert 0<=v["seen"]<=v["within"]<=100 and 0<=v["cross"]<=100
                    assert v["loss"]>=0
        acc=r["arms"]["turn"]
        assert {(a["step"],a["index"]) for a in acc["audit"]}=={(s,i) for i in (0,10,19) for s in cfg["check_steps"]}
        for arm in ["turn","reverse","project"]:
            d=r["arms"][arm]["diagnostics"]
            assert d["count"]==cfg["steps"][1]*20 and d["max_ratio"]<=cfg["nu"]+1e-5
            assert d["progress_error"]<1e-4
        assert acc["diagnostics"]["max_risk"]<=1e-8
        assert r["arms"]["equal"]["diagnostics"]["length_residual"]<1.e-5
        json.dumps(r,allow_nan=False)
        results.append(r)
    return results


def row(order,seed,arm,first,end):
    base=first["score"][0]["seen"]
    o,n=end["score"]
    return dict(order=order,seed=seed,arm=arm,t1=base,old=o["seen"],new=n["seen"],
                avg=(o["seen"]+n["seen"])/2,af=base-o["seen"],
                old_in=o["within"],new_in=n["within"],old_cross=o["cross"],new_cross=n["cross"],
                old_loss=o["loss"],new_loss=n["loss"],ms=end["ms"],mean_ms=end["mean_ms"],
                seconds=end["seconds"],t1_seconds=first["seconds"],mib=end["peak_mib"])


def collect(rows,cfg):
    entries=[]
    effects=[]
    audit=[]
    for r in rows:
        by={}
        for arm in cfg["arms"]+cfg["external"]:
            a,b=(r["first"],r["arms"][arm]) if arm in cfg["arms"] else r["external"][arm]
            entry=row(r["order"],r["seed"],arm,a,b)
            by[arm]=entry
            entries.append(entry)
        for ref in ("plain","reverse","equal","project","adam","muon"):
            effects.append(dict(order=r["order"],seed=r["seed"],ref=ref,
                **{k:by["turn"][k]-by[ref][k] for k in ("old","new","avg","af","old_in","old_cross","new_in","new_cross","old_loss","new_loss")}))
        for a in r["arms"]["turn"]["audit"]:
            audit.append(dict(order=r["order"],**a))
    summary=[]
    for arm in cfg["arms"]+cfg["external"]:
        group=[v for v in entries if v["arm"]==arm]
        avg={k:mean(g[k] for g in group) for k in group[0] if k not in ("order","seed","arm")}
        sd={k+"_sd":stdev(g[k] for g in group) for k in ("old","new","avg","af")}
        summary.append(dict(arm=arm,**avg,**sd))
    pairs=[v for v in effects if v["ref"]=="plain"]
    delta={k:mean(v[k] for v in pairs) for k in pairs[0] if k not in ("order","seed","ref")}
    gains=sum(v["old"]>1e-8 for v in pairs)
    rule=cfg["gate"]
    checks=dict(old=delta["old"]>=rule["old"]-1e-8,new=delta["new"]>=rule["new"]-1e-8,
                avg=delta["avg"]>rule["avg"]+1e-8,positive=gains>=rule["win"])
    status=dict(pairs=len(pairs),delta=delta,positive=gains,checks=checks,
                passed=all(checks.values()),audit_count=len(audit),
                median_relative=median(z["relative"] for z in audit),max_relative=max(z["relative"] for z in audit),
                max_progress=max(r["arms"]["turn"]["diagnostics"]["progress_error"] for r in rows),
                avg_ratio=mean(r["arms"]["turn"]["diagnostics"]["mean_ratio"] for r in rows),
                probe_cosine=mean(r["boundary"]["probe_cosine"] for r in rows),
                seconds_probe=mean(r["boundary"]["seconds"] for r in rows))
    return dict(streams=entries,summary=summary,effects=effects,audit=audit),status


def main():
    cfg=read(HERE/"lock.json")
    rows=validate(OUT,cfg)
    tables,status=collect(rows,cfg)
    for name,data in tables.items():
        with (OUT/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    (OUT/"decision.json").write_text(json.dumps(status,allow_nan=False,indent=2)+"\n")
    for v in tables["summary"]:
        print(v["arm"],{k:round(d,4) for k,d in v.items() if k!="arm" and not k.endswith("_sd")})
    print(json.dumps(status))


if __name__=="__main__":
    main()
