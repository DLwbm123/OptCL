"""Compare signed erosion, angular controls and old/new transfer across matched runs."""
from pathlib import Path
import json,csv,math
from statistics import mean

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
gate=cfg["gate"]


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(r):
    a,b=r["scores"]
    return dict(old=a["seen"],new=b["seen"],avg=(a["seen"]+b["seen"])/2,
      old_ce=a["nll"],new_ce=b["nll"],old_inside=a["within"],new_inside=b["within"])


def run():
    assert len(list(out.glob("pair-??.json")))==9
    pairs,path,checks,summary=[],[],[],[]
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={k:p[k] for k in ("i","kind","order","seed")}
        assert p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        k="language" if p["kind"]=="language" else "vision"
        assert p["steps"]==cfg["steps"][k] and p["prior"]>0
        assert set(p["arms"])==set(cfg["arms"])
        b=p["arms"]["base"]
        ref=scores(b)
        for arm in cfg["arms"]:
            v=p["arms"][arm]
            r=v["stats"]
            if arm!="base":
                assert r["steps"]==p["steps"] and r["worst"]<=0 and r["score"]<=0 and r["norm_residual"]<1.e-4
                checks.append(dict(**tag,arm=arm,**r))
            m=scores(v)
            assert all(math.isfinite(x) for x in m.values())
            assert [x["step"] for x in v["diag"]]==[i*cfg["cut"][k] for i in range(1,4)]
            for u,w in zip(v["diag"],b["diag"]):
                assert 0<=u["erosion"]<=u["norm"]/p["prior"]+1.e-5
                assert w["erosion"]>0
                path.append(dict(**tag,arm=arm,**u,prior=p["prior"],
                                 ratio=u["erosion"]/w["erosion"],norm_ratio=u["norm"]/w["norm"]))
            pairs.append(dict(**tag,arm=arm,initial=p["initial"]["seen"],**m,
                        **{"delta_"+key:value-ref[key] for key,value in m.items()},
                        erosion=path[-1]["erosion"],ratio=path[-1]["ratio"],norm_ratio=path[-1]["norm_ratio"],
                        signed=path[-1]["signed"],share=r.get("share",0.),seconds=v["seconds"],
                        time_ratio=v["seconds"]/b["seconds"],peak_mib=v["peak_mib"],
                        two_snapshots_mib=p["n_matrix"]*8/2**20))
    by={a:[r for r in pairs if r["arm"]==a] for a in cfg["arms"]}
    for arm,rs in by.items():
        for kind in ["all"]+cfg["settings"]:
            group=[r for r in rs if kind in ("all",r["kind"])]
            assert len(group)==(9 if kind=="all" else 3)
            summary.append(dict(arm=arm,kind=kind,
              **{k:mean(r[k] for r in group) for k in
                  "old new delta_old delta_new delta_avg delta_old_inside delta_new_inside ratio norm_ratio signed share time_ratio".split()},
              erosion_wins=sum(r["ratio"]<1 for r in group),old_wins=sum(r["delta_old"]>0 for r in group),
              worst_new=min(r["delta_new"] for r in group),unsafe=sum(r["delta_new"]<gate["min_new"]-1.e-9 for r in group)))
    def compare(arm):
        both=list(zip(by["history"],by[arm]))
        assert all(x["i"]==y["i"] for x,y in both)
        diff={k:mean(x[k]-y[k] for x,y in both) for k in ("old","new","avg")}
        ok=diff["old"]>=gate["contrast_old"] and diff["new"]>=gate["contrast_new"]
        return dict(**diff,wins=sum(x["old"]>y["old"] for x,y in both),supported=ok)
    contrasts={a:compare(a) for a in by if a!="history"}
    overall=next(r for r in summary if r["arm"]=="history" and r["kind"]=="all")
    ok=all(r["delta_old"]>0 for r in summary if r["arm"]=="history" and r["kind"]!="all")
    performance=(ok and overall["old_wins"]>=gate["min_win"] and overall["delta_old"]>=gate["min_old"]
          and overall["delta_new"]>=gate["avg_new"] and not overall["unsafe"])
    d=dict(performance=performance,positive_by_model=ok,
           erosion=overall["erosion_wins"]>=gate["min_erosion_wins"],
           position=contrasts["current"]["supported"],direction=contrasts["scrambled"]["supported"],
           horizon=contrasts["instant"]["supported"],contrasts=contrasts)
    for name,rows in [("paired",pairs),("trajectory",path),("checks",checks),("summary",summary)]:
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
