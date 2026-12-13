"""All schedule controls are paired within a model and order/seed. No outcome-based choices."""
from pathlib import Path
from statistics import mean
import json,csv,math

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
gate=cfg["gate"]


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(z):
    a,b=z
    return dict(old=a["seen"],new=b["seen"],avg=(a["seen"]+b["seen"])/2,old_ce=a["nll"],
            new_ce=b["nll"],old_inside=a["within"],new_inside=b["within"])


def cases(rows):
    for kind in ["all"]+cfg["settings"]:
        yield kind,[r for r in rows if kind=="all" or r["kind"]==kind]


def run():
    assert len(list(out.glob("pair-??.json")))==9
    paired,post,scheduling,summary=[],[],[],[]
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={f:p[f] for f in ("i","order","seed","kind")}
        assert p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        kind="language" if p["kind"]=="language" else "vision"
        assert p["steps"]==cfg["steps"][kind] and p["cut"]==cfg["cut"][kind]
        a=p["arms"]
        assert set(a)==set(cfg["arms"])
        fb=a["feedback"]
        timing=fb["decisions"]
        n=(p["steps"]-1)//cfg["period"]
        assert len(timing)==len(fb["gaps"])==n
        assert timing==[g>0 for g in fb["gaps"]]==a["weight"]["decisions"]
        shifted=a["shift"]["decisions"]
        assert shifted==timing[n//2:]+timing[:n//2] and sum(shifted)==sum(timing)
        assert all(math.isfinite(g) for g in fb["gaps"])
        scheduling.append(dict(**tag,checks=n,triggered=sum(timing),fraction=mean(timing),
            first_half=mean(timing[:n//2]),last_half=mean(timing[n//2:]),
            different=sum(u!=v for u,v in zip(timing,shifted)),
            hamming=mean(u!=v for u,v in zip(timing,shifted)),
            before_ce_gap=mean(fb["gaps"]),after_ce_gap=mean(min(x,0.) for x in fb["gaps"]),
            avoided=mean(max(x,0.) for x in fb["gaps"]),ledger_mib=8*p["n_matrix"]/2**20))
        base=metrics(a["base"]["scores"])
        for arm in cfg["arms"]:
            value=a[arm]
            m=metrics(value["scores"])
            audit=metrics(value["audit"])
            assert all(math.isfinite(x) for x in (*m.values(),*audit.values(),value["r"],value["p"]))
            assert arm=="feedback" or not value["gaps"]
            if arm not in ("feedback","weight","shift"):
                assert not value["decisions"]
            r=value["stats"]
            if arm!="base":
                assert r["steps"]==(p["cut"] if arm=="prefix" else p["steps"])
                assert r["worst"]<=0 and r["score"]<=0
            else:
                assert m==audit
            paired.append(dict(**tag,arm=arm,initial=p["initial"]["seen"],**m,
                  **{"delta_"+k:v-base[k] for k,v in m.items()},r=value["r"],p=value["p"],
                  resets=sum(value["decisions"]),seconds=value["seconds"],time_ratio=value["seconds"]/a["base"]["seconds"],
                  peak_mib=value["peak_mib"],active=r.get("changed",0),rejections=r.get("rejected",0)))
            post.append(dict(**tag,arm=arm,
                    **{"removed_"+k:audit[k] for k in audit},
                    **{"feedback_"+k:audit[k]-base[k] for k in audit},
                    **{"direct_"+k:m[k]-audit[k] for k in audit}))
    arms={arm:[r for r in paired if r["arm"]==arm] for arm in cfg["arms"]}
    for arm,rr in arms.items():
        for kind,group in cases(rr):
            diag=[r for r in post if r["arm"]==arm and kind in ("all",r["kind"])]
            summary.append(dict(arm=arm,kind=kind,
                **{k:mean(r[k] for r in group) for k in
                  "old new delta_old delta_new delta_avg delta_old_inside delta_new_inside time_ratio peak_mib".split()},
                **{k:mean(r[k] for r in diag) for k in
                  "direct_old direct_new feedback_old feedback_new".split()},
                worst_new=min(r["delta_new"] for r in group),
                old_wins=sum(r["delta_old"]>0 for r in group),unsafe=sum(r["delta_new"]<gate["min_new"]-1.e-9 for r in group)))
    def compare(arm):
        rs=list(zip(arms["feedback"],arms[arm]))
        assert all(a["i"]==b["i"] for a,b in rs)
        return dict(**{k:mean(a[k]-b[k] for a,b in rs) for k in ("old","new","avg")},
                    wins=sum(a["avg"]>b["avg"] for a,b in rs))
    contrasts={a:compare(a) for a in arms if a!="feedback"}
    overall=next(r for r in summary if r["arm"]=="feedback" and r["kind"]=="all")
    ok=all(r["delta_old"]>0 for r in summary if r["arm"]=="feedback" and r["kind"]!="all")
    perf=(ok and overall["old_wins"]>=gate["min_win"] and overall["delta_old"]>=gate["min_old"]
          and overall["delta_new"]>=gate["avg_new"] and not overall["unsafe"])
    effect=all(contrasts[x]["avg"]>=gate["contrast"] and contrasts[x]["new"]>=gate["retain"]
               for x in ("weight","shift"))
    d=dict(performance=perf,distinct=effect,positive_by_model=ok,contrasts=contrasts,
           triggered=sum(r["triggered"] for r in scheduling),checks=sum(r["checks"] for r in scheduling),
           changed_times=sum(r["different"] for r in scheduling),mean_rate=mean(r["fraction"] for r in scheduling))
    for name,rows in [("paired",paired),("post",post),("schedule",scheduling),("summary",summary)]:
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
