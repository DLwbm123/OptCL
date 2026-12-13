"""Reconstruct all acceptance decisions and the preregistered paired tests."""
from pathlib import Path
from statistics import mean
from math import isfinite
import csv
import json

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
eps=1e-8
methods=("base","end","early","online","trained","random")
values=("old","new","within","new_within","old_ce","new_ce")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(pair):
    x,y=pair
    a=(x["seen"],y["seen"],x["within"],y["within"],x["nll"],y["nll"])
    assert all(map(isfinite,a)) and all(0<=v<=100+eps for v in a[:4])
    return dict(zip(values,a))


def check(meta,arm,branch,attempts,ticks):
    text=meta["kind"]=="language"
    steps=cfg["steps"]["language" if text else "vision"]
    assert branch["steps"]==steps
    turns=branch["rotations"]
    end=cfg["turns"]
    assert [q["tick"] for q in turns]==([end] if arm=="base" else list(range(1,end+1)))
    for q in turns:
        tick=q["tick"]
        pre=q["pre"]
        angle=q["angle"]
        assert q["step"]==round(steps*tick/end)
        assert q["protect"]<=-q["required"]<=0
        assert q["n"]==(32 if text else 128)
        assert pre["n"]==(240 if text else 300)
        assert 0<q["matrices"]<=dict(language=32,cnn=20,transformer=49)[meta["kind"]]
        seq=q["attempts"]
        assert [p["angle"] for p in seq]==cfg["angles"][:min(len(cfg["angles"])-1,cfg["angles"].index(angle)+1)]
        tag=dict(**meta,arm=arm,tick=tick,step=q["step"])
        for p in seq:
            ok=p["correct"]>=pre["correct"] and p["ce"]<=pre["ce"]+cfg["ce_slack"]
            assert p["ok"]==ok==(angle==p["angle"]) and p["n"]==pre["n"]
            assert max(p[k] for k in ("spectrum","inverse","fro"))<cfg["spectrum_tolerance"]
            assert p["min_distance"]>0
            attempts.append(dict(**tag,pre_ce=pre["ce"],pre_count=pre["correct"],**p))
        ticks.append(dict(**tag,angle=angle,attempts=len(seq),seconds=q["seconds"],
                          proxy=q["proxy"],margin=q["protect"],required=q["required"],
                          dual=q["dual"],matrices=q["matrices"]))
    if arm in ("base","online") and not turns[-1]["angle"]:
        a,b=branch["scores"].values()
        assert a==b
    if arm=="online" and not any(v["angle"] for v in turns[:-1]):
        assert branch["scores"]["early"] is not None


def run():
    rows,attempts,ticks,costs=[],[],[],[]
    assert len(list(out.glob("pair-??.json")))==6
    for i in range(1,7):
        r=json.loads((out/f"pair-{i:02d}.json").read_text())
        kind=r["setting"]
        assert r["i"]==i and r["split"]=="development" and cfg["settings"][(i-1)%3]==kind
        assert [r["order"],r["seed"]]==cfg["pairs"][(i-1)//3]
        assert r["panels"]==([960,240,240] if kind=="language" else [4200,300,300])
        meta=dict(i=i,kind=kind,order=r["order"],seed=r["seed"])
        branches=r["branches"]
        assert set(branches)==set(cfg["variants"])
        scores={}
        for arm,b in branches.items():
            check(meta,arm,b,attempts,ticks)
            scores.update({key:metrics(obs) for key,obs in b["scores"].items()})
            costs.append(dict(**meta,arm=arm,seconds=b["seconds"],peak_mib=b["peak_mib"],
                    setup_seconds=r["first_seconds"],anchor_mib=r["anchor_bytes"]/2**20,
                    turn_seconds=sum(q["seconds"] for q in b["rotations"])))
        assert set(scores)==set(methods)
        for arm in ("online","trained","random"):
            if not any(v["angle"] for v in branches[arm]["rotations"]):
                assert scores[arm]==scores["base"]
        if not any(v["angle"] for v in branches["online"]["rotations"][:-1]):
            assert scores["early"]==scores["base"]
        for method,s in scores.items():
            initial=r["initial"]["seen"]
            rows.append(dict(**meta,method=method,initial=initial,**s,forget=initial-s["old"],
                        **{"delta_"+k:v-scores["base"][k] for k,v in s.items()}))
    summary=[]
    for kind in cfg["settings"]+["all"]:
        for method in methods:
            batch=[r for r in rows if (kind=="all" or kind==r["kind"]) and method==r["method"]]
            avg={k:mean(x[k] for x in batch) for k in ["old","new","forget"]+["delta_"+v for v in values]}
            summary.append(dict(kind=kind,method=method,n=len(batch),**avg,
                wins=sum(x["delta_old"]>eps for x in batch),
                drops=sum(x["delta_new"]<-cfg["gate"]["cost"]-eps for x in batch),
                worst=min(x["delta_new"] for x in batch)))
    gate=cfg["gate"]
    allrows={x["method"]:x for x in summary if x["kind"]=="all"}
    a=allrows["online"]
    t=allrows["trained"]
    e=allrows["end"]
    conditions=dict(per_model=all(x["delta_old"]>=gate["old"]-eps for x in summary
                        if x["kind"]!="all" and x["method"]=="online"),
            wins=a["wins"]>=gate["min_wins"],no_large_drop=a["drops"]==0,
            persistent=allrows["early"]["delta_old"]>eps,
            over_end=a["old"]>e["old"]+eps,over_random=a["old"]>allrows["random"]["old"]+eps,
            vs_end_new=a["new"]>=e["new"]-gate["cost"]-eps,
            heldout=(a["drops"]<t["drops"] or
                    (a["drops"]==t["drops"] and a["worst"]>t["worst"]+eps))
                    and a["old"]>=t["old"]-gate["cost"]-eps)
    decision=dict(gate=conditions,advance=all(conditions.values()),
            missed=[x["i"] for x in rows if x["method"]=="online" and x["delta_new"]<-gate["cost"]-eps],
            accepted={arm:sum(x["angle"]>0 for x in ticks if x["arm"]==arm) for arm in cfg["variants"]},
            attempts=len(attempts),max_spectrum=max(x["spectrum"] for x in attempts))
    for name,data in [("paired",rows),("summary",summary),("turns",ticks),("attempts",attempts),("costs",costs)]:
        save(name,data)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    run()
