"""Rebuild the state, outcome and out-of-order forecast tables."""
from pathlib import Path
import csv,json
import numpy as np
from analysis_core import predict,validate,effects

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(z):
    a,b=z
    return dict(old=a["seen"],new=b["seen"],within=a["within"],new_within=b["within"],
                old_ce=a["nll"],new_ce=b["nll"])


def load():
    status=[]
    trace=[]
    endpoints=[]
    states=[]
    samples=[]
    assert cfg["arms"][:8]==["000","100","010","001","110","101","011","111"]
    n=len(cfg["pairs"])*len(cfg["settings"])
    assert len(list(out.glob("pair-??.json")))==n
    for i in range(1,n+1):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={k:p[k] for k in ("i","order","seed","kind")}
        assert i==p["i"] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        kind=p["kind"]
        assert kind==cfg["settings"][(i-1)%3]
        mode="language" if kind=="language" else "vision"
        assert p["cut"]==cfg["cut"][mode] and p["steps"]==cfg["steps"][mode]
        end=p["steps"]-p["cut"]
        assert p["prefix"]["steps"]==p["cut"] and p["suffix"]["steps"]==end
        assert p["residual"]<1e-10 and p["impulse"]>0
        group=p["trajectories"]
        assert set(group)==set(cfg["arms"])
        lags=sorted(set(cfg["lags"]+[end]))
        baseline=group["000"]
        go=np.array(p["endpoint_gram"])
        validate(go)
        assert go.shape==(7,7)
        g0=np.array(p["forecasts"]["0"])
        size=np.sqrt(g0[0,0])
        correction=np.sqrt(g0[1,1])
        assert size>0 and correction>0
        assert np.allclose(g0[0],g0[-1],rtol=1e-9,atol=1e-20)
        c=correction
        f=np.sqrt(max(0,g0[0,0]+g0[1,1]-2*g0[0,1]))
        status.append(dict(**tag,cut=p["cut"],end=end,pulse=p["impulse"],
            prefix_norm=size,correction=c,feedback=f,feedback_rel=f/c,
            gain=size/c,projection=g0[0,1]/c**2,cosine=g0[0,1]/(c*size),
            coherence=c/np.sqrt(p["energy"]),first=np.sqrt(g0[2,2]),second=np.sqrt(g0[3,3]),
            residual=p["residual"],seconds=p["seconds"],peak_mib=p["peak_mib"]))
        for k,j in enumerate(lags):
            label="end" if j==end else str(j)
            g=np.array(p["forecasts"][str(j)])
            validate(g)
            assert g.shape==(5,5) and np.allclose(g[:4,:4],g0[:4,:4],atol=1.e-20)
            assert np.isclose(g[-1,-1],group["111"][k]["norm"]**2,atol=1.e-20)
            if j>0:
                samples.append((dict(**tag,lag=label,horizon=j),g))
        for idx,code in enumerate(cfg["arms"]):
            rows=group[code]
            assert [r["lag"] for r in rows]==lags
            if code=="impulse":
                assert rows[0]["m"]==rows[0]["v"]==0.
                assert np.isclose(rows[0]["norm"],p["impulse"])
            if len(code)==3:
                for key,bit in zip(["norm","m","v"],code):
                    assert (rows[0][key]>0)==(bit=="1")
                if idx:
                    assert np.isclose(rows[-1]["norm"]**2,go[idx-1,idx-1],atol=1.e-20)
            for row,ref in zip(rows,baseline):
                assert row["matrix"]<=row["norm"]+1e-9
                if code=="000":
                    assert row["norm"]==row["m"]==row["v"]==0.
                j=row["lag"]
                label="end" if j==end else str(j)
                scale=p["impulse"] if code=="impulse" else size
                info=dict(**tag,arm=code,lag=label,horizon=j)
                trace.append(dict(**info,**{k:v for k,v in row.items() if k not in ("lag","scores")},
                              ratio=row["norm"]/scale,relative_path=row["norm"]/max(ref["path"],1e-25)))
                if "scores" in row:
                    x,y=scores(row["scores"]),scores(ref["scores"])
                    endpoints.append(dict(**info,initial=p["initial"]["seen"],**x,
                          forget=p["initial"]["seen"]-x["old"],
                          **{"delta_"+a:x[a]-b for a,b in y.items()}))
        assert group["111"][0]["scores"]==group["continue"][0]["scores"]
        states.append(dict(**tag,**effects(go)))
    return status,trace,endpoints,states,samples


def report():
    status,trace,outcomes,states,samples=load()
    forecasts=predict(samples,cfg["ridge"])
    summary=[]
    for lag in ("1","5","15","30","end"):
        for model in ["carry","D","DC","DM","DV","DMV","DCMV"]:
            batch=[x for x in forecasts if x["model"]==model and x["lag"]==lag]
            assert len(batch)==9
            summary.append(dict(lag=lag,model=model,**{k:np.mean([x[k] for x in batch])
                    for k in ("error","cosine","length")}))
    ends={(x["i"],x["model"]):x["error"] for x in forecasts if x["lag"]=="end"}
    gain=np.array([ends[j,"D"]-ends[j,"DCMV"] for j in range(1,10)])
    influence=np.array([r["retain_moments"] for r in states])
    gate=cfg["gate"]
    decision=dict(forecast=bool(gain.mean()>=gate["gain"] and sum(gain>0)>=gate["share"] and
                      np.all(gain.reshape(3,3).mean(0)>=0)),gain=float(gain.mean()),improved=int(sum(gain>0)),
                  gain_by_kind=dict(zip(cfg["settings"],gain.reshape(3,3).mean(0).tolist())),
                  state=bool(np.median(influence)>gate["drift"] and sum(influence>gate["drift"])>=gate["share"]),
                  median_state=float(np.median(influence)),state_count=int(sum(influence>gate["drift"])),
                  interaction=bool(np.median([s["nonlinear"] for s in states])>gate["interaction"]))
    for name,rows in [("prefix",status),("trajectory",trace),("outcomes",outcomes),("states",states),
                      ("forecasts",forecasts),("summary",summary)]:
        save(name,rows)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    report()
