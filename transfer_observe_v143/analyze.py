"""Assess two distinct counterfactuals. Never pool windows as independent runs."""
from pathlib import Path
from statistics import mean
import json,csv,sys
import numpy as np
sys.path.insert(0,str(Path("../transfer_state_v141").resolve()))
from analysis_core import validate,distances

cfg=json.loads(Path("lock.json").read_text())
out=Path("results")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def relative(g,i,j):
    assert g[j,j]>0.
    return float(np.sqrt(max(0.,(g[i,i]+g[j,j]-2*g[i,j])/g[j,j])))


def run():
    rows,per,score,summary=[],[],[],[]
    k=cfg["window"]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={f:p[f] for f in ("i","order","seed","kind")}
        assert p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        steps=cfg["steps"]["language" if p["kind"]=="language" else "vision"]
        n=steps//(2*k)
        assert p["steps"]==steps and len(p["blocks"])==n and p["probes"]==2*n
        assert p["rotations"]["steps"]==n*k and p["rotations"]["worst"]<=0
        first=p["blocks"][0]
        aux=np.asarray(first["local_gram"])
        ix=[0,1,2,3,4,6]
        assert np.allclose(first["global_gram"],aux[np.ix_(ix,ix)],atol=1.e-18,rtol=1.e-10)
        for target in ("global","local"):
            names=cfg["models"]+(cfg["local_only"] if target=="local" else [])
            for j,b in enumerate(p["blocks"],1):
                assert b["step"]==j*2*k
                g=np.asarray(b[target+"_gram"])
                assert g.shape==(len(names)+1,)*2
                validate(g)
                for col,m in enumerate(names):
                    rows.append(dict(**tag,target=target,step=b["step"],model=m,
                             **distances(g,np.eye(len(names))[col]),true_norm=float(np.sqrt(g[-1,-1])),
                             now_error=relative(g,col,3),versus_exact=relative(g,col,4)))
            for m in names:
                seq=[r for r in rows if r["i"]==i and r["target"]==target and r["model"]==m]
                per.append(dict(**tag,target=target,model=m,n=n,
                        **{key:mean(r[key] for r in seq) for key in
                          ("error","cosine","length","true_norm","now_error","versus_exact")},
                        first=seq[0]["error"],last=seq[-1]["error"]))
        a,b=p["scores"]["base"],p["scores"]["live"]
        r=p["rotations"]
        score.append(dict(**tag,old=a[0]["seen"],new=a[1]["seen"],rot_old=b[0]["seen"],
                    rot_new=b[1]["seen"],delta_old=b[0]["seen"]-a[0]["seen"],
                    delta_new=b[1]["seen"]-a[1]["seen"],
                    changed=r["changed"],share=r["share"],relative=r["relative"],probes=p["probes"],
                    fp32_three_mib=p["n_params"]*12/2**20,peak_mib=p["peak_mib"],seconds=p["seconds"]))
    assert len(rows)==321*11
    d={}
    gate=cfg["gate"]
    for target in ("global","local"):
        names=cfg["models"]+(cfg["local_only"] if target=="local" else [])
        by={m:[r for r in per if r["target"]==target and r["model"]==m] for m in names}
        for model in names:
            for kind in ["all"]+cfg["settings"]:
                sel=[s for s in by[model] if kind=="all" or s["kind"]==kind]
                summary.append(dict(target=target,kind=kind,model=model,
                     **{f:mean(r[f] for r in sel) for f in
                         ("error","cosine","first","last","length","now_error","versus_exact")}))
        err=mean(r["error"] for r in by["sparse"])
        gains=[a["error"]-b["error"] for a,b in zip(by["C"],by["sparse"])]
        wins=sum(g>0 for g in gains)
        d[target]=dict(error=err,gain=mean(gains),wins=wins,
                  passed=err<gate["error"] and mean(gains)>=gate["gain"] and wins>=gate["majority"])
    for name,series in [("summary",summary),("prediction",per),("windows",rows),("scores",score)]:
        save(name,series)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
