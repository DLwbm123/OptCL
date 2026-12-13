"""Paired development changes. Every veto in protocol.md is reported individually."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
cfg=json.loads((root/"lock.json").read_text())
arms=cfg["arms"]
gate=cfg["gate"]
eps=gate["eps"]
metrics=("old","old_within","new","new_within","new_cross","new_vs_old","avg",
         "old_ce","new_ce","check","check_within","check_cross","risk","risk_within","risk_cross")
parts=("risk","check","new")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def readout(obs,baseline,kind):
    vals={}
    for k in ("old","new","check","risk"):
        v,b=obs[k],baseline[k]
        n=v["n"]
        assert n==b["n"]==((120 if k in parts[:2] else 300) if kind=="language"
                            else (150 if k in parts[:2] else 500))
        assert 0<=v["correct"]<=v["restricted"]<=v["within"]<=n
        assert v["correct"]-b["correct"]==v["won"]-v["lost"]
        vals[k]=100*v["correct"]/n
        vals[k+"_ce"]=v["ce"]
        fields=["within","restricted","won","lost","other","outside"]
        if k in parts:
            assert v["correct"]<=v["cross"]<=v["vs_old"]<=n
            assert v["within"]+v["cross"]-n<=v["correct"]
            assert v["lost"]==v["in_only"]+v["out_only"]+v["both"]
            if kind!="language":
                assert v["cross"]==v["vs_old"]
            for f in ("within","cross","vs_old"):
                assert v[f]-b[f]==v[f+"_won"]-v[f+"_lost"]
                fields.extend([f+"_won",f+"_lost"])
            fields.extend(["cross","vs_old","in_only","out_only","both"])
        vals.update({k+"_"+f:100*v[f]/n for f in fields})
    vals["avg"]=(vals["new"]+vals["old"])/2
    assert all(math.isfinite(v) for v in vals.values())
    return vals


def stats(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]
            if k not in ("i","seed","order","arm","kind","signal")}


def analyze():
    pairs,paths,cosines,timing=[],[],[],[]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        row=json.loads((out/f"pair-{i:02d}.json").read_text())
        kind=row["kind"]
        assert row["split"]=="development" and row["i"]==i
        assert [row["order"],row["seed"]]==cfg["pairs"][(i-1)//3]
        assert kind==cfg["settings"][(i-1)%3]
        assert row["steps"]==cfg["steps"]["language" if kind=="language" else "vision"]
        assert set(row["arms"])==set(arms)
        tag={k:row[k] for k in ("i","kind","order","seed")}
        diag,plan=row["diagnostics"],row["plan"]
        assert 0<=plan["memory"]["energy"]<=1.+eps
        timing.append(dict(**tag,**plan["memory"],**{k:v for k,v in diag.items() if type(v)!=dict},
            **{k:v for k,v in row.items() if k.endswith("seconds") or k=="peak_mib"}))
        for k in ("proxy","teacher","full","static","shuffled","memory"):
            values=diag["cosines"][k]
            assert all(abs(v)<=1+eps for v in values.values())
            cosines.append(dict(**tag,signal=k,**values))
        base=row["arms"]["base"]
        ref=readout(base,base,kind)
        for a in arms:
            scores=readout(row["arms"][a],base,kind)
            diff={"delta_"+k:scores[k]-ref[k] for k in metrics}
            pairs.append(dict(**tag,arm=a,**scores,**diff,target_gain=diag["conditional_gain"][a]))
            if a=="base":
                continue
            r=plan["records"][a]
            cert=plan["bounds"].get(a,{})
            assert r["norm_error"]<1.e-5 and r["active"]<=plan["planes"]
            assert r["native"]<=0. if r["accepted"] else scores==ref
            gap=None
            if cert:
                assert 0.<=cert["lower"]<=cert["upper"]<=1.+eps
                gap=cert["upper"]-cert["lower"]
                terms=cfg["channels"].get(a,["teacher","new"])
                if cert["degenerate"]:
                    assert r["actual"]==0.
                else:
                    actual=min(r["fraction"][k] for k in terms)
                    assert abs(actual-cert["lower"])<1.e-4
                    assert actual>=0 or not r["accepted"]
            paths.append(dict(**tag,arm=a,accepted=r["accepted"],active=r["active"],
                planes=plan["planes"],actual=r["actual"],error=r["norm_error"],native=r["native"],
                lower=cert.get("lower"),upper=cert.get("upper"),gap=gap,iterations=cert.get("iterations"),
                **{"fraction_"+k:r["fraction"][k] for k in sorted(r["fraction"])}))
    summary,alignment,contrasts=[],[],[]
    for group in ["all"]+cfg["settings"]:
        def sub(data,key,name):
            return [r for r in data if r[key]==name and (group=="all" or r["kind"]==group)]
        for a in arms:
            rows=sub(pairs,"arm",a)
            assert len(rows)==(9 if group=="all" else 3)
            joint=sum(min(r["delta_old"],r["delta_new"])>eps for r in rows)
            worst={f"worst_{k}":min(r["delta_"+k] for r in rows)
                   for k in ("new","new_within","new_cross")}
            wins={f"wins_{k}":sum(r["delta_"+k]>eps for r in rows) for k in metrics[:6]}
            summary.append(dict(group=group,arm=a,n=len(rows),joint=joint,**wins,**worst,**stats(rows)))
            if a!="memory":
                main=sub(pairs,"arm","memory")
                for k in (*metrics,"check_within_lost","check_cross_lost","check_lost",
                          "new_within_lost","new_cross_lost","new_lost","target_gain"):
                    delta=[r[k]-s[k] for r,s in zip(main,rows)]
                    contrasts.append(dict(group=group,reference=a,metric=k,difference=mean(delta),
                        larger=sum(v>eps for v in delta),equal=sum(abs(v)<=eps for v in delta),
                        smaller=sum(v< -eps for v in delta)))
        for k in ("proxy","teacher","full","static","shuffled","memory"):
            values=sub(cosines,"signal",k)
            main=sub(cosines,"signal","memory")
            alignment.append(dict(group=group,signal=k,**stats(values),
                raw_higher=sum(p["raw"]>q["raw"]+eps for p,q in zip(main,values)),
                plane_higher=sum(p["plane"]>q["plane"]+eps for p,q in zip(main,values))))
    table={r["arm"]:r for r in summary if r["group"]=="all"}
    cs={r["signal"]:r for r in alignment if r["group"]=="all"}
    proposed=table["memory"]
    by=[r for r in summary if r["group"]!="all" and r["arm"]=="memory"]
    tests={}
    def put(key,test):
        tests[key]=bool(test)
    put("cos_positive",cs["memory"]["raw"]>eps)
    for key in ("proxy","static","shuffled"):
        put("cos_vs_"+key,cs["memory"]["raw"]>cs[key]["raw"]+eps and
            cs[key]["raw_higher"]>=gate["wins"])
    put("old_within",proposed["delta_old_within"]>eps and
        proposed["wins_old_within"]>=gate["wins"] and min(r["delta_old_within"] for r in by)>=-eps)
    for key in ("proxy","split"):
        put("old_within_vs_"+key,proposed["delta_old_within"]>table[key]["delta_old_within"]+eps)
    put("old",proposed["delta_old"]>=gate["old"]-eps and proposed["wins_old"]>=gate["wins"]
        and min(r["delta_old"] for r in by)>eps)
    for key in ("new","new_within","new_cross"):
        put(key+"_mean",proposed["delta_"+key]>=gate["new"]-eps)
        put(key+"_worst",proposed["worst_"+key]>=gate["worst"]-eps)
    put("old_vs_maximin",proposed["old"]-table["maximin"]["old"]>=gate["keep"]-eps)
    put("new_vs_maximin",proposed["new"]-table["maximin"]["new"]>=gate["improve"]-eps)
    for key in ("check_within_lost","check_cross_lost"):
        put(key+"_vs_combined",proposed[key]<table["combined"][key]-eps)
    for key in ("fixed","maximin","split","proxy","combined"):
        put("average_vs_"+key,proposed["avg"]>table[key]["avg"]+eps)
    for title,rows in dict(paired=pairs,summary=summary,contrasts=contrasts,solver=paths,
                            cosines=cosines,alignment=alignment,resources=timing).items():
        save(title,rows)
    decision=dict(split=cfg["split"],pairs=len(timing),primary="memory",tests=tests,
                  failures=[k for k,v in tests.items() if not v],passed=all(tests.values()))
    (out/"decision.json").write_text(json.dumps(decision,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(decision["passed"],decision["failures"])


if __name__=="__main__":
    analyze()
