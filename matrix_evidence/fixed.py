"""Cross-protocol audit of two fixed settings, keeping logged fallbacks distinct."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median_low,mean

folder=Path(__file__).resolve().parent
root=folder.parent
fields=("ap","old","af","learn","last","old_drop")


def read(path):
    return json.loads(path.read_text())


def parameter(k):
    p,=root.glob("*_v%d/plan.json"%k)
    return read(p)["parameters"][0]


def write(name,records):
    with (folder/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,list(records[0]),lineterminator="\n")
        w.writeheader()
        for row in records:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


def key(row):
    return tuple(row[k] for k in ("setting","model","order","seed"))


def audit(row,bounded):
    path=(root/row["source"]).parent
    v=int(row["version"])
    i=int(row["row"])
    plan=read(path.parent/"plan.json")
    run=read(path/f"run-{i}.json")
    assert plan["rate"]==.1 and plan["development_only"]
    assert run["rule"]==row["rule"] and run["parameters"]==plan["parameters"][i]
    p=dict(run["parameters"])
    if v==288:
        assert p.pop("bounded") is bounded
    direct=parameter(276 if bounded else 265)
    controls=[s["checks"] for s in run["stages"]]
    stats=[s["prior_stats"] for s in controls]
    scores=[median_low(t[2] for t in lines)*80. for lines in stats]
    active=[len(s.get("dual",[])) for s in controls]
    provenance="same_parameters"
    if row["setting"]=="external_DER++":
        assert v in (230,243,297)
        assert not p.pop("match",False) and p.pop("kind","split")=="split"
        assert p==parameter(230)
        assert all(p[k]==direct[k] for k in p if k!="prior")
        # Both the identity and the saturating pool map zero to zero.
        assert all(t[2]==0. and t[3]==1. for lines in stats for t in lines)
        assert not any(active)
        provenance="zero_initial_scores"
    else:
        assert min(scores)>=1. and all(s.get("context",[1.])==[1.] for s in controls)
        if v==257:
            assert not bounded and p=={k:x for k,x in direct.items() if k!="condition"}
            provenance="context_one"
        elif v==255:
            assert not bounded and p=={k:x for k,x in direct.items() if k not in ("coefficient","condition")}
            assert not any(active[1:])
            provenance="context_one_no_late_arrival"
        else:
            assert p==direct,(v,i,p)
        if bounded:
            assert all(len(s["row_stats"])==m for s,m in zip(controls,active,strict=True))
    return dict(evidence=provenance,min_context_input=min(scores),max_context_input=max(scores),
                first_targets=active[0],later_targets=sum(active[1:]),record=str((path/f"run-{i}.json").relative_to(root)))


def compare(rows):
    refs={key(x):x for x in rows if x["rule"]=="FOGO" and x["diagnostic_only"]=="0"}
    cases={"external_DER++":{(230,"split"),(243,"split"),(297,"split")},
           "current_only":{(257,"pressure"),(265,"context_pressure"),(288,"context_pressure"),
                           (276,"bounded_rows"),(279,"bounded_rows"),(288,"bounded_rows")},
           "PACS":{(255,"dual"),(267,"context_pressure"),(284,"bounded_rows")}}
    out=[]
    for r in rows:
        k=key(r)
        if (int(r["version"]),r["rule"]) not in cases.get(k[0],set()):
            continue
        assert r["diagnostic_only"]=="0"
        settings=(False,True) if k[0]=="external_DER++" else (r["rule"]=="bounded_rows",)
        for bounded in settings:
            info=audit(r,bounded)
            ref=refs.get(k)
            data=dict(setting=k[0],model=k[1],row_bound=int(bounded),order=k[2],seed=k[3],
                      version=r["version"],row=r["row"],**info,paired=int(ref is not None),
                      ref_version=ref["version"] if ref else "")
            for j in fields:
                data[j]=float(r[j])
                data["ref_"+j]=float(ref[j]) if ref else ""
                data["delta_"+j]=float(r[j])-float(ref[j]) if ref else ""
            out.append(data)
    assert len({(key(x),x["row_bound"]) for x in out})==len(out)
    return out


def aggregate(rows,common=True):
    same=defaultdict(set)
    for r in rows:
        same[key(r)].add(r["row_bound"])
    by=defaultdict(list)
    for r in rows:
        if r["paired"] and (not common or len(same[key(r)])==2):
            by[r["setting"],r["model"],r["row_bound"]].append(r)
    for (setting,model,bounded),group in sorted(by.items()):
        out=dict(setting=setting,model=model,row_bound=bounded,pairs=len(group))
        for k in fields:
            for col in ("ref_"+k,k,"delta_"+k):
                out[col]=mean(r[col] for r in group)
        out["higher_ap"]=sum(r["delta_ap"]>0. for r in group)
        out["less_drop"]=sum(r["delta_old_drop"]<0. for r in group)
        out["held_acquisition"]=sum(min(r["delta_learn"],r["delta_last"])>=-2.500001 for r in group)
        yield out


if __name__=="__main__":
    with (folder/"runs.csv").open(newline="") as f:
        a=compare(list(csv.DictReader(f)))
    b=list(aggregate(a))
    write("fixed_streams",a)
    write("fixed_common",b)
    write("fixed_fogo",list(aggregate(a,common=False)))
    print(len(a),"settings on",len({r["record"] for r in a}),"distinct trajectories")
    for r in b:
        print(r["setting"],r["model"],r["row_bound"],r["pairs"],
              *(round(r[k],3) for k in ("ref_ap","ap","delta_old","delta_af","delta_learn","delta_last","delta_old_drop")))
