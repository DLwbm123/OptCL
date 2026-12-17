"""Paired descriptive evaluation for the fixed four-domain pipeline."""
from pathlib import Path
import json
import math
import sys
from statistics import mean,stdev

here=Path(__file__).resolve().parent
out=here/"results"
reference=here.parent/"visual_benchmark_v170"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

fields=("ap","af","old","learn","last","first","end_af","steps","history_mib","minutes","peak_mib")


def profile(x,role,cells):
    job=x["job"]
    z=x["stages"]
    assert job[:2]==[0,0] and len(z)==4
    assert x["rule"]==dict(FOGO="reference",v169="path",v209="full")[role]
    assert sum(x["info"]["tests"])+sum(x["info"]["train"])==9991
    label=dict(role=role,order=job[2],seed=job[3])
    mat={}
    for t,s in enumerate(z):
        assert s["stage"]==t+1 and len(s["all"])==t+1 and s["epochs"]==15
        assert s["steps"]==math.ceil(x["info"]["train"][t]/32)*15
        assert s["secs"]>0 and s["peak"]>0 and s["history"]>0 and s["exit_s"]>=0
        if role=="v209":
            assert x["gpu"]==4 and s["lr"]==[[0,.1]] and s["rates"]==[.1]
            a=s["checks"]
            assert a["state"]==s["history"]==291536 and a["steps"]==s["steps"]
            assert a["matrices"]==21 and a["carried"]==(21 if t else 0)
            assert a["uphill"]==0 and a["gradient_work"]>0 and a["max_energy_excess"]<.01
            assert a["proposal_uphill"]<1.e-4 and a["proposal_violation"]<1.e-4
        for j,v in enumerate(s["all"]):
            count=x["info"]["tests"][j]
            assert 0<=v<=1 and abs(v*count-round(v*count))<1.e-4
            mat[t,j]=100*v
            cells.append(dict(**label,stage=t+1,task=j+1,domain=x["info"]["sequence"][j],
                              hits=round(v*count),n=count,accuracy=100*v))
    final=[mat[3,j] for j in range(4)]
    end=mean(max(mat[t,j] for t in range(j,4))-final[j] for j in range(3))
    scores=x["metrics"]
    af=scores["cl/forgetting"]*100
    assert abs(mean(final)-scores["cl/avg_acc"]*100)<1.e-5 and abs(af-100*z[-1]["af"])<1.e-5
    assert abs(af-mean(100*scores[f"final/forgetting_t{i}"] for i in range(3)))<1.e-5
    return dict(**label,ap=mean(final),af=af,old=mean(final[:-1]),learn=mean(mat[j,j] for j in range(4)),
                last=final[-1],first=final[0],end_af=end,steps=sum(s["steps"] for s in z),
                history_mib=max(s["history"] for s in z[:-1])/2**20,
                minutes=sum(s["secs"]+s["exit_s"] for s in z)/60,peak_mib=max(s["peak"] for s in z)/2**20)


def analyze():
    plan=read(here/"plan.json")
    assert plan["baseline"]==[0,6,8,10,12,14] and plan["rules"]==["full"]*6
    raw=[read(out/f"run-{i}.json") for i in range(6)]
    runs,pairs,cells,means=[],[],[],[]
    for i,b in enumerate(plan["baseline"]):
        a=read(reference/"results"/f"run-{b}.json")
        c=read(reference/"results"/f"run-{b+1}.json")
        z=raw[i]
        assert a["info"]==c["info"]==z["info"]
        assert z["job"]==plan["jobs"][i]==c["job"]==a["job"][:-1]+[1]
        main=profile(z,"v209",cells)
        runs.append(main)
        for name,r in (("FOGO",a),("v169",c)):
            prev=profile(r,name,cells)
            runs.append(prev)
            diff={k:main[k]-prev[k] for k in fields}
            assert diff["steps"]==0 and abs(4*diff["ap"]-3*diff["old"]-diff["last"])<1.e-5
            pairs.append(dict(role="minus_"+name,order=main["order"],seed=main["seed"],**diff))
    for role in ("FOGO","v169","v209","minus_FOGO","minus_v169"):
        subset=[r for r in runs+pairs if r["role"]==role]
        assert len(subset)==6 and len({(r["order"],r["seed"]) for r in subset})==6
        means.append(dict(role=role,n=len(subset),**{k:mean(r[k] for r in subset) for k in fields},
                          **{k+"_sd":stdev(r[k] for r in subset) for k in fields}))
    d=means[-2]
    subset=[r for r in pairs if r["role"]=="minus_FOGO"]
    wins={k:sum((1 if k!="af" else -1)*r[k]>1.e-8 for r in subset) for k in ("ap","af","old")}
    tests=dict(ap=d["ap"]>0,af=d["af"]<0,old=d["old"]>0,learn=d["learn"]>=-plan["tolerance"],
               last=d["last"]>=-plan["tolerance"],ap_wins=wins["ap"]>=plan["min_wins"],
               af_wins=wins["af"]>=plan["min_wins"])
    decision=dict(wins=wins,conditions=tests,passed=all(tests.values()))
    for name,rows in (("runs",runs),("paired",pairs),("cells",cells),("summary",means)):
        save(out,name,rows)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    analyze()
