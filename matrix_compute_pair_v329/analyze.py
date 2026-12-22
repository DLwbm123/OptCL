"""Checks and paired summarization for the resident minibatch computation."""
from pathlib import Path
from statistics import median,quantiles
from math import isfinite
import csv
import json

here=Path(__file__).resolve().parent
out=here/"results"
cfg=json.loads((here/"plan.json").read_text())
log=json.loads((out/"run-0.json").read_text())
assert log["gpu"]==7 and log["version"]==cfg["version"] and log["job"]==cfg["jobs"][0]
assert log["numel"]==11436618
arms=cfg["arms"]
M=2**20


def write(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def flops():
    ref,=(here.parent).glob("*_v230/results/run-0.json")
    observed=json.loads(ref.read_text())["stages"][1]["checks"]["prior_stats"]
    assert log["shapes"]==[r[:2] for r in observed]
    data=[]
    for i,(m,n) in enumerate(log["shapes"]):
        r=min(8,max(1,min(m,n)//4))
        sites=(32*64//m)**2 if i<20 else 1
        # 20 convolutions, then two dense matrices. One multiply-add equals two FLOPs.
        data.append(dict(index=i,m=m,n=n,rank=r,sites=sites,parameters=m*n,
                         spectral=16*m*n*min(m,n),history=16*m*n*r+4*(m+n)*r*r,
                         factors=(m+n)*r,forward=2*m*n*sites))
    write("operators",data)
    t={k:sum(x[k] for x in data) for k in ("parameters","spectral","history","factors","forward")}
    print(t)
    print("batch 128+32",1.+(t["spectral"]+t["history"])/(3.*160*t["forward"]))
    assert abs(4*t["factors"]-log["records"]["history"]["inter_state"])<4096


def summarize():
    size=len(arms)
    rows=log["windows"]
    assert len(rows)==4*size**2
    write("blocks",rows)
    totals=[]
    for mode in ("full","isolated"):
        times={}
        for name in arms:
            sample=sorted((d for d in rows if d["arm"]==name and d["mode"]==mode),key=lambda x:x["block"])
            assert [x["block"] for x in sample]==list(range(2*size))
            assert sorted(x["position"] for x in sample)==sorted(list(range(size))*2)
            assert all(isfinite(x[t]) and x[t]>0. for x in sample for t in ("wall","cuda"))
            times[name]=[x["wall"] for x in sample]
            rec=log["records"][name]
            ratio=[t/b for t,b in zip(times[name],times["adam"],strict=True)]
            q1,_,q3=quantiles(ratio,n=4,method="inclusive")
            mid=median(times[name])
            speed=cfg["batch"]/mid*1000 if mode=="full" else 0.
            d=dict(mode=mode,arm=name,wall_ms=mid,cuda_ms=median(x["cuda"] for x in sample),
                   paired_ratio=median(ratio),q25=q1,q75=q3,ratio_of_medians=mid/median(times["adam"]),
                   ratio_min=min(ratio),ratio_max=max(ratio),current_per_s=speed,
                   state_mib=rec["state"]/M,inter_mib=rec["inter_state"]/M,
                   transient_mib=max(x["extra"] for x in sample)/M,
                   peak_increment_mib=(max(x["extra"] for x in sample)+rec["state"])/M,
                   boundary_ms=rec["boundary_ms"],rebuild_ms=rec.get("rebuild_ms",0.),
                   first_state_mib=rec["first_state"]/M)
            totals.append(d)
            print(mode,name,*(round(d[k],3) for k in ("wall_ms","cuda_ms","paired_ratio","q25","q75","state_mib","inter_mib","transient_mib","boundary_ms","rebuild_ms")))
    for name in ("history","joint"):
        rec=log["records"][name]
        assert rec["historical_norm_sq"]>0.
        print(name,rec["activation"],rec["accepted"],rec["chart_steps"])
    write("summary",totals)


if __name__=="__main__":
    flops()
    summarize()
