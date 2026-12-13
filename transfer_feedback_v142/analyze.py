"""No fitting on new runs. Decode the matched-gradient and five-step probes."""
from pathlib import Path
import numpy as np
import json,csv
from statistics import mean,median
from freeze import fit
from analysis_core import validate,distances

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
weights=json.loads(Path("coefficients.json").read_text())


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(z):
    a,b=z
    return dict(old=a["seen"],new=b["seen"],within=a["within"],new_within=b["within"],
                old_ce=a["nll"],new_ce=b["nll"])


def decode(g):
    validate(g)
    p,m,v,f,y=np.eye(5)
    def norm(x):
        return float(max(x@g@x,0.)**.5)
    def cos(x,z):
        return (x@g@z)/max(norm(x)*norm(z),1.e-30)
    h=m+v
    assert norm(y)>0 and norm(p)>0
    return dict(start=norm(p),m=norm(m),v=norm(v),direct=norm(h),feedback=norm(f),
       drift=norm(y),feedback_ratio=norm(f)/max(norm(h),1.e-30),
       feedback_rel=norm(f)/norm(y),direct_rel=norm(h)/norm(y),
       drift_gain=norm(y)/norm(p),mv_cos=cos(m,v),hf_cos=cos(h,f),
       history_cos=cos(p,y),replay_cos=cos(p+h,y),
       **{"proj_"+k:(x@g@y)/(y@g@y) for k,x in zip("WmvF",[p,m,v,f])})


def run():
    fitted=fit()
    for key,vector in weights.items():
        assert np.allclose(fitted[key],vector,atol=1.e-10)
    checks,terms,outcomes,windows,per=[],[],[],[],[]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={k:p[k] for k in ("i","order","seed","kind")}
        assert p["verified"] and p["i"]==i and p["split"]==cfg["split"]
        assert p["kind"]==cfg["settings"][(i-1)%3] and [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        kind="language" if p["kind"]=="language" else "vision"
        assert p["cut"]==cfg["cut"][kind] and p["steps"]==cfg["steps"][kind]
        horizon=p["steps"]-p["cut"]
        assert p["prefix"]["steps"]==p["random_prefix"]["steps"]==p["cut"]
        assert [r["lag"] for r in p["snapshots"]]==cfg["lags"]+[horizon]
        first=p["snapshots"][0]
        initial=np.sqrt(first["gram"][0][0])
        end=p["snapshots"][-1]
        checks.append(dict(**tag,seconds=p["seconds"],peak_mib=p["peak_mib"],
                 shared_exact=p["verified"],start=initial,
                 end=end["gram"][-1][-1]**.5,rotated_share=p["prefix"]["share"],
                 random_share=p["random_prefix"]["share"],c=p["prefix"]["correction"],
                 random_c=p["random_prefix"]["correction"],random_start=p["random"]["start"],
                 random_end=p["random"]["end"],moments_end=p["moments_only"]["end"]))
        for row in p["snapshots"]:
            assert row["closure"]<1e-9 and np.isfinite(row["initial_rounding"])
            h=row["lag"]
            d=decode(np.array(row["gram"]))
            assert abs(sum(d["proj_"+k] for k in "WmvF")-1)<1e-6
            if h==0:
                assert d["direct"]==d["feedback"]==0.
            terms.append(dict(**tag,lag=str(h) if h<horizon else "end",horizon=h,**d,
                       closure=row["closure"],rounding=row["initial_rounding"]))
        for lag,bs in p["scores"].items():
            ref=scores(bs["base"])
            if int(lag)==horizon:
                bs.update(moments_only=p["moments_only"]["scores"],random=p["random"]["scores"])
            if int(lag)==0:
                assert bs["live"]==bs["frozen"]==bs["direct"]
            for arm,z in bs.items():
                obs=scores(z)
                outcomes.append(dict(**tag,lag=lag if int(lag)<horizon else "end",arm=arm,
                                 initial=p["initial"]["seen"],**obs,
                                 **{"delta_"+k:v-ref[k] for k,v in obs.items()}))
        n=cfg["window"]
        assert [w["start"] for w in p["windows"]]==list(range(0,horizon,n))
        prior=None
        for window in p["windows"]:
            start=window["start"]
            g=np.asarray(window["gram"])
            validate(g)
            if prior is not None:
                assert np.isclose(prior,g[0,0],atol=1.e-18)
            prior=g[-1,-1]
            for key,c in weights.items():
                windows.append(dict(**tag,start=start,model=key,**distances(g,np.array(c))))
        assert np.isclose(prior,end["gram"][-1][-1],atol=1.e-18)
        for key in weights:
            group=[r for r in windows if r["i"]==i and r["model"]==key]
            per.append(dict(**tag,model=key,n=len(group),error=mean(x["error"] for x in group),
                         first=group[0]["error"],later=mean(x["error"] for x in group[1:]),
                         last=group[-1]["error"],cosine=mean(x["cosine"] for x in group)))
    assert len(windows)==432*len(weights)
    final=[t for t in terms if t["lag"]=="end"]
    ratios=[t["feedback_ratio"] for t in final]
    gate=cfg["gate"]
    count=sum(x>=gate["feedback_ratio"] for x in ratios)
    by={k:[r["error"] for r in per if r["model"]==k] for k in weights}
    gains=[a-b for a,b in zip(by["D"],by["DMV"])]
    improved=sum(x>0 for x in gains)
    err=mean(by["DMV"])
    d=dict(median_ratio=median(ratios),n_over=count,feedback=median(ratios)>=gate["feedback_ratio"] and
           count>=gate["majority"],err=err,gain=mean(gains),improved=improved,
           rolling=err<gate["rolling_error"] and mean(gains)>=gate["rolling_gain"] and improved>=gate["majority"])
    for name,rows in [("checks",checks),("effects",terms),("outcomes",outcomes),("windows",windows),("prediction",per)]:
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
