"""Paired development analysis. No hyperparameter fitting or arm selection."""
from pathlib import Path
from statistics import mean,median
import json
import csv
import math

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def estimates(s):
    a,b=s["scores"]
    return dict(old=a["seen"],new=b["seen"],avg=(a["seen"]+b["seen"])/2,
               old_inside=a["within"],new_inside=b["within"],old_ce=a["nll"],new_ce=b["nll"])


def cases(rows):
    for kind in ["all"]+cfg["settings"]:
        yield kind,[r for r in rows if kind=="all" or r["kind"]==kind]


def run():
    assert len(list(out.glob("pair-??.json")))==9
    pairs,controls,hist,summary=[],[],[],[]
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={k:p[k] for k in ("i","order","seed","kind")}
        assert p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        steps=cfg["steps"]["language" if p["kind"]=="language" else "vision"]
        assert p["steps"]==steps and set(p["arms"])==set(cfg["arms"])
        b=p["arms"]["base"]
        ref=estimates(b)
        for arm in cfg["arms"]:
            s=p["arms"][arm]
            obs=estimates(s)
            r=s["stats"]
            assert all(math.isfinite(f) for f in obs.values())
            assert len(s["drift"])==3 and min(s["drift"])>0
            pairs.append(dict(**tag,arm=arm,initial=p["initial"]["seen"],**obs,
                **{"delta_"+k:v-ref[k] for k,v in obs.items()},
                early=s["drift"][0],middle=s["drift"][1],end=s["drift"][2],
                drift_ratio=s["drift"][-1]/b["drift"][-1],
                seconds=s["seconds"],time_ratio=s["seconds"]/b["seconds"],peak_mib=s["peak_mib"],
                one_state_mib=p["n_matrix"]*4/2**20))
            if arm!="base":
                assert r["steps"]==steps and r["worst"]<=0 and r["changed"]+r["rejected"]<=steps
                if arm!="step":
                    assert r["norm_residual"]<1.e-4 and r["score"]<=0
                fields="steps changed rejected share worst new_change score written_relative planned_relative moment_relative plan_rounding norm_residual"
                controls.append(dict(**tag,arm=arm,**{k:r.get(k) for k in fields.split()}))
            if arm in ("joint","now","teacher"):
                assert [x["step"] for x in s["trace"]]==[steps//3,steps*2//3,steps]
                for f,x in enumerate(s["trace"],1):
                    assert x["gap"]>0 and x["total"]>0 and x["immediate"]>0
                    # Algebraic closure of Y = R + F + rounding via scalar moments.
                    squared=x["total"]**2+x["feedback"]**2+2*x["feedback_cos"]*x["total"]*x["feedback"]
                    assert abs(max(squared,0.)**.5-x["gap"])<=x["rounding"]+1.e-8
                    hist.append(dict(**tag,arm=arm,third=f,**x,propagation=x["total"]/x["immediate"],
                          feedback_ratio=x["feedback"]/x["total"],rel_rounding=x["rounding"]/x["gap"]))
            else:
                assert not s["trace"]
    by={a:[r for r in pairs if r["arm"]==a] for a in cfg["arms"]}
    gate=cfg["gate"]
    for arm in cfg["arms"]:
        for kind,rows in cases(by[arm]):
            summary.append(dict(arm=arm,kind=kind,**{k:mean(s[k] for s in rows) for k in
                   "old new avg delta_old delta_new delta_avg delta_old_inside delta_new_inside drift_ratio time_ratio peak_mib".split()},
                   worst_new=min(r["delta_new"] for r in rows),old_wins=sum(r["delta_old"]>0 for r in rows),
                   bad_new=sum(r["delta_new"]<gate["min_new"] for r in rows)))
    def compare(a,b):
        assert all(r["i"]==s["i"] for r,s in zip(by[a],by[b]))
        delta={f:mean(r[f]-s[f] for r,s in zip(by[a],by[b])) for f in ("old","new","avg")}
        return dict(**delta,wins=sum(r["old"]>s["old"] for r,s in zip(by[a],by[b])))
    overall=next(r for r in summary if r["arm"]=="joint" and r["kind"]=="all")
    positive=all(r["delta_old"]>0 for r in summary if r["arm"]=="joint" and r["kind"]!="all")
    test=(overall["delta_old"]>=gate["min_old"] and overall["old_wins"]>=gate["min_win"]
          and positive and overall["worst_new"]>=gate["min_new"] and overall["delta_new"]>=gate["avg_new"])
    contrasts={a:compare("joint",a) for a in ("base","write","now","step")}
    distinct=all(contrasts[a]["old"]>=gate["ablation_old"] and contrasts[a]["new"]>=gate["ablation_new"]
                 for a in ("write","now"))
    traces=[]
    for a in ("joint","now","teacher"):
        for f in (1,2,3):
            for kind,rows in cases([r for r in hist if r["arm"]==a and r["third"]==f]):
                traces.append(dict(arm=a,kind=kind,third=f,
                    **{k:median(x[k] for x in rows) for k in
                    "propagation feedback_ratio immediate_cos actual_cos feedback_cos rel_rounding".split()}))
    for name,rows in [("paired",pairs),("controls",controls),("history",hist),
                      ("summary",summary),("medians",traces)]:
        save(name,rows)
    d=dict(performance=test,distinct=distinct,all_architectures=positive,joint_vs=contrasts,
           teacher_vs={a:compare("teacher",a) for a in ("base","step")})
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
