"""Summarize descriptive transfer diagnostics. Does not choose any action."""
from pathlib import Path
import csv
import json
from statistics import mean


def run(root=Path(__file__).resolve().parent):
    out=root/"results"
    cfg=json.loads((root/"lock.json").read_text())
    main,h=cfg["gate"]["primary"],cfg["gate"]["reference"]
    eps=cfg["gate"]["eps"]
    def load(table):
        with (out/(table+".csv")).open() as fp:
            return list(csv.DictReader(fp))
    def save(name,rows):
        with (out/(name+".csv")).open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    idx={(r["i"],r["arm"]):r for r in load("finite")}
    paired=load("paired")
    changes=[]
    for a in [r for r in paired if r["arm"]==main]:
        i=a["i"]
        m,b=idx[i,main],idx[i,h]
        def delta(k):
            return float(m[k])-float(b[k])
        tag={k:a[k] for k in ("cohort","kind","order","seed","i")}
        outrow=dict(**tag,moved=int(a["changed"])>0,radius=a["radius"],relative_l2=a["relative_l2"],
             teacher_retention=a["retention"],old=delta("old"),old_gradient=delta("old_linear"),
             old_ce_gain=-delta("old_ce"),new=delta("new"),average=delta("avg"))
        for p in ("risk","check","new"):
            for k in ("boundary","within_only","cross_only","lost","won"):
                outrow[p+"_"+k]=delta(p+"_"+k)
        if cfg.get("signed",False):
            for p in ("risk","check","new"):
                for k in ("tight","credit","net"):
                    outrow[p+"_"+k]=delta(p+"_"+k)
                outrow[p+"_net_better"]=outrow[p+"_net"]< -eps
            if main=="net":
                assert outrow["risk_net"]<=eps
            else:
                assert main in cfg["boundary"]["joint"]
                data=json.loads((out/f"pair-{int(i):02d}.json").read_text())
                selected=data["plan"]["finite"]
                winner=selected["selected"][main]["stats"]
                for term in (main,"teacher_ce"):
                    change=winner[term]-selected["parent"][term]
                    assert change<=eps
                    outrow["risk_"+term]=change*(1. if term=="teacher_ce" else 100.)
        else:
            assert outrow["risk_boundary"]<=eps
        assert outrow["risk_lost"]<=eps
        outrow.update(source_better=outrow["risk_boundary"]< -eps,
            independent_better=outrow["check_boundary"]< -eps,dev_better=outrow["new_boundary"]< -eps,
            fewer_errors=outrow["new_lost"]< -eps,more_errors=outrow["new_lost"]>eps,
            better_new=outrow["new"]>eps,old_at_least_tied=outrow["old"]>=-eps)
        changes.append(outrow)
    save("transfer",changes)
    trials=load("trials")
    merged=[]
    for term in dict.fromkeys(r["term"] for r in trials):
        for radius in ("all",*map(str,cfg["boundary"]["radii"])):
            block=[r for r in trials if r["term"]==term and (radius=="all" or r["radius"]==radius)]
            valid=[r for r in block if r["feasible"]=="True"]
            active=[r for r in valid if int(r["changed"])>0]
            gains=[r for r in active if float(r["predicted"])>eps]
            merged.append(dict(term=term,radius=radius,total=len(block),valid=len(valid),changed=len(active),
                accepted_changes=sum(r["finite_pass"]=="True" for r in active),predicted_positive=len(gains),
                positive_to_worse=sum(float(r["actual"])< -eps for r in gains),
                mean_gap=mean(float(r["gap"]) for r in block),max_gap=max(float(r["gap"]) for r in block),
                mean_seconds=mean(float(r["seconds"]) for r in block)))
    save("solver",merged)


if __name__=="__main__":
    run()
