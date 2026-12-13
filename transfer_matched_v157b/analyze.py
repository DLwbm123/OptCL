"""Fresh order check for the lower envelope. Matched rotations are offline diagnostics only."""
import csv
import json
import runpy
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
prior=runpy.run_path(str(root.parent/"transfer_consensus_v157/analyze.py"))
cfg=json.loads((root/"lock.json").read_text())
gate=cfg["gate"]
eps=gate["eps"]
primary=gate["primary"]
arms=cfg["arms"]
diagnostic=gate["diagnostics"]


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_pairs():
    pairs,records,matched,times=[],[],[],[]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        d=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert d["split"]=="development" and d["i"]==i
        assert d["kind"]==cfg["settings"][(i-1)%3]
        assert [d["order"],d["seed"]]==cfg["pairs"][(i-1)//3]
        assert d["steps"]==cfg["steps"]["language" if d["kind"]=="language" else "vision"]
        assert set(d["arms"])==set(arms)
        tag={k:d[k] for k in ("i","order","seed","kind")}
        p=d["plan"]
        geom=p["geometry"]
        diag=d["diagnostics"]
        base=d["arms"]["base"]
        ref=prior["score"](base,base,d["kind"])
        times.append(dict(**tag,**p["calibration"],**p["memory"],
            **{k:v for k,v in d.items() if k.endswith("seconds") or k=="peak_mib"}))
        for k in ["matched","half"]:
            a,b=(geom[k+"_"+s]["norm"] for s in ("pool","worst"))
            assert geom[k+"_mismatch"]<1e-4 and abs(a-b)<=1.e-4*max(a,b,1.e-12)
            for side in ["pool","worst"]:
                assert abs(geom["half_"+side]["norm"]-.5*geom["matched_"+side]["norm"])<1.e-5
        for a in arms:
            if a in diagnostic:
                matched.append(dict(**tag,arm=a,**geom[a],mismatch=geom[a.split("_")[0]+"_mismatch"]))
                assert abs(geom[a]["err"])<1.e-5
            elif a!="base":
                records.append(prior["verify"](tag,a,p["records"][a],p["bounds"].get(a,{}),p))
            s=prior["score"](d["arms"][a],base,d["kind"])
            if a not in diagnostic and a!="base" and not p["records"][a]["accepted"]:
                assert s==ref
            extra={}
            for k in ("check","new"):
                part=diag[k]
                assert base[k]["cross"]==part["originally_won"]
                raw,cap=part["raw"][a],part["capacity"]
                assert abs(part["fractions"][a]-(raw/cap if cap else 0.))<eps
                extra[k+"_linear"]=part["fractions"][a]
                extra[k+"_raw"]=raw
                extra[k+"_nonlinear"]=s[k+"_loss_gain"]-raw
                extra[k+"_flip"]=raw>eps and s[k+"_loss_gain"]< -eps
            diff={"delta_"+k:s[k]-ref[k] for k in prior["metrics"]}
            pairs.append(dict(**tag,arm=a,**s,**extra,**diff))
    return pairs,records,matched,times


def run():
    pairs,solver,matched,timing=read_pairs()
    summary,diffs,lookup=[],[],{}
    comparisons=[(primary,x) for x in ["base","fixed","maximin"]+gate["references"]]
    comparisons+=[("matched_worst","matched_pool"),("half_worst","half_pool")]
    for group in ["all"]+cfg["settings"]+[str(x[0]) for x in cfg["pairs"]]:
        def sub(name):
            return [r for r in pairs if r["arm"]==name and group in ("all",str(r["order"]),r["kind"])]
        lookup[group]={}
        for a in arms:
            subset=sub(a)
            assert len(subset)==(9 if group=="all" else 3)
            row=dict(group=group,arm=a,n=len(subset),diagnostic=a in diagnostic,**prior["summarize"](subset))
            summary.append(row)
            lookup[group][a]=row
        for left,right in comparisons:
            cur,ref=sub(left),sub(right)
            assert [a["i"] for a in cur]==[b["i"] for b in ref]
            for k in ("avg","old","old_within","old_cross","new","new_cross","new_within",
                      "check_cross","check_linear","new_linear","check_loss_gain","new_loss_gain",
                      "check_raw","new_raw","new_cross_lost","new_cross_won"):
                vals=[x[k]-y[k] for x,y in zip(cur,ref)]
                diffs.append(dict(group=group,arm=left,reference=right,metric=k,difference=mean(vals),
                    larger=sum(v>eps for v in vals),equal=sum(abs(v)<=eps for v in vals),
                    smaller=sum(v< -eps for v in vals)))
    models=sum(lookup[k][primary]["delta_avg"]>eps for k in cfg["settings"])
    orders=sum(lookup[str(o)][primary]["delta_avg"]>eps for o,_ in cfg["pairs"])
    allrows=lookup["all"]
    def assess(a,b):
        def better(k):
            return allrows[a][k]>allrows[b][k]+eps
        return dict(linear=better("check_linear") and better("new_linear"),
                    loss=better("check_loss_gain") and better("new_loss_gain"),accuracy=better("new_cross"))
    decision=dict(primary=primary,models=models,orders=orders,
        exploratory=allrows[primary]["delta_avg"]>eps and models>=gate["positive_models"]
                    and orders>=gate["positive_orders"],
        comparisons={x+"_vs_"+y:assess(x,y) for x,y in comparisons},
        location=all(assess(primary,k)["linear"] for k in ("length","permuted")),
        max_mismatch=max(r["mismatch"] for r in matched),
        diagnostic_aggregate_violations=sum(not r["aggregate_ok"] for r in matched),
        diagnostic_local_violations=sum(r["positive_planes"]>0 for r in matched))
    for name,rows in dict(paired=pairs,summary=summary,contrasts=diffs,geometry=matched,
                          solver=solver,diagnostics=timing).items():
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    run()
