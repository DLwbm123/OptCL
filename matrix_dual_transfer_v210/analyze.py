"""Compare the locked two-sided rule and an equal-length control, after completion."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
out=here/"results"
prior=here.parent/"transfer_matrix_v169"/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

fields=("ap","af","old","learn","last","early","first","steps","state")


def score(r,role,cells,checks):
    phase=r["phase"]
    n=4 if phase==4 else 10
    tag=dict(phase=phase,model=r["model"],order=r["order"],seed=r["seed"],role=role)
    cells_by_id={}
    assert r["split"]==("decision" if n==4 else "development") and len(r["stages"])==n
    for t,s in enumerate(r["stages"],1):
        assert s["stage"]==t and s["peak"]>0 and s["loop"]>0
        assert s["steps"]==(15*dict(photo=9,art_painting=11,sketch=20,cartoon=12)[r["sequence"][t-1]] if n==4 else 540)
        if role=="FOGO":
            assert s["rates"]==[.00005,.00005,.000005]
        else:
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert s["proposal_uphill"]<1.e-4 and s["proposal_violation"]<1.e-4
            assert s["max_energy_excess"]<.01 and s["max_length_error"]<.001
            assert s["matrices"]==(21 if r["model"]=="cnn" else 52)
            assert s["carried"]==(s["matrices"]-int(n==10) if t>1 else 0)
            expected=(291536 if r["model"]=="cnn" else 362568)+24*int(n==10)
            assert s["state"]==expected
            if t>1:
                z=s["proposal"]
                assert 0<=z["active"]<=1 and 0<=z["relative_length"]<1.001
                assert all(0<=z[q]<1.001 for q in ("left_fraction","right_fraction"))
                checks.append(dict(**tag,stage=t,excess=s["max_energy_excess"],
                                   match_error=s["max_length_error"],**z))
        assert len(s["hits"])==len(s["total"])==t
        for j,(h,k) in enumerate(zip(s["hits"],s["total"],strict=True),1):
            assert 0<=h<=k and k==r["stages"][-1]["total"][j-1] and k>0
            cells_by_id[t,j]=100*h/k
            if n==10:
                assert h<=s["within"][j-1]<=k==500
                assert h<=s["groups"][j-1][j-1] and sum(s["groups"][j-1])==500
            cells.append(dict(**tag,stage=t,task=j,hits=h,total=k,
                              within=s["within"][j-1] if n==10 else None))
    a=cells_by_id
    return dict(**tag,ap=mean(a[n,j] for j in range(1,n+1)),old=mean(a[n,j] for j in range(1,n)),
                af=mean(max(a[t,j] for t in range(j,n+1))-a[n,j] for j in range(1,n)),
                learn=mean(a[j,j] for j in range(1,n+1)),last=a[n,n],
                early=mean(a[n,j] for j in range(1,n//2+1)),first=a[n,1],
                steps=sum(s["steps"] for s in r["stages"]),state=max(s["state"] for s in r["stages"]))


def reference(phase,m,j):
    return read(prior/f"run-{phase}-{m}-{j}-99.json")


def compare(a,b):
    keys=("phase","model","order","seed")
    assert all(a[k]==b[k] for k in keys)
    d={k:a[k]-b[k] for k in fields}
    n=4 if a["phase"]==4 else 10
    assert abs(n*d["ap"]-(n-1)*d["old"]-d["last"])<1.e-6
    return dict(**{k:a[k] for k in keys},role="minus_"+b["role"],**d)


def analyze():
    plan=read(here/"plan.json")
    assert plan["frozen"] and plan["replay_owner"] is None and len(plan["jobs"])==24
    raw=[read(out/f"run-{i}.json") for i in range(24)]
    lookup={}
    for i,r in enumerate(raw):
        phase,m,j,o,s=r["job"]
        assert plan["jobs"][i]==r["job"] and r["phase"]==phase
        assert plan["rules"][i]==r["rule"] and plan["devices"][i]==r["device"]==4
        assert plan["models"][m]==r["model"] and r["order"]==o and r["seed"]==s
        lookup[phase,m,j,r["rule"]]=r
    assert len(lookup)==24
    rows,pairs,cells,summaries,checks=[],[],[],[],[]
    decision={}
    for phase in (4,5):
        prev=list(csv.DictReader((prior/f"summary-{phase}.csv").open()))
        for m,model in enumerate(plan["models"]):
            block=[]
            for j in range(4):
                g=reference(phase,m,j)
                f=lookup[phase,m,j,"full"]
                assert g["job"]==[m,j,99]
                same=("phase","model","order","seed","sequence","split")
                assert all(g[k]==f[k] for k in same)
                for a,b in zip(g["stages"],f["stages"],strict=True):
                    assert all(a[k]==b[k] for k in ("nparam","frozen","total","steps"))
                x=score(f,"full",cells,checks)
                y=score(g,"FOGO",cells,checks)
                z=compare(x,y)
                block.extend([x,y,z])
                pairs.append(z)
                rows.extend([x,y])
                if j in (0,3):
                    control=lookup[phase,m,j,"length"]
                    assert control["job"]==f["job"] and all(control[k]==f[k] for k in same)
                    assert all(f["stages"][0][k]==control["stages"][0][k] for k in ("hits","total"))
                    y=score(control,"length",cells,checks)
                    z=compare(x,y)
                    rows.append(y)
                    pairs.append(z)
                    block.extend([y,z])
            votes={}
            for role in ("full","FOGO","minus_FOGO","length","minus_length"):
                selected=[r for r in block if r["role"]==role]
                n=len(selected)
                assert n==(2 if "length" in role else 4)
                d=dict(phase=phase,model=model,role=role,n=n,
                       **{k:mean(r[k] for r in selected) for k in fields},
                       **{k+"_sd":stdev(r[k] for r in selected) for k in fields})
                summaries.append(d)
                if role=="FOGO":
                    r,=[v for v in prev if v["model"]==model and v["arm"]=="99"]
                    assert all(abs(d[k]-float(r["acc" if k=="ap" else k]))<1.e-6 for k in fields[:7])
                if role.startswith("minus_"):
                    wins=sum(v["old"]>1.e-8 for v in selected)
                    target="primary" if n==4 else "direction"
                    gate=dict(old=d["old"]>=plan["min_old"]-1.e-8,wins=wins>=(3 if n==4 else 2),
                              ap=d["ap"]>1.e-8,af=d["af"]<-1.e-8,
                              learn=d["learn"]>=-plan["tolerance"]-1.e-8,
                              last=d["last"]>=-plan["tolerance"]-1.e-8)
                    votes[target]=dict(old_wins=wins,criteria=gate,passed=all(gate.values()))
                    print(phase,model,role,{k:round(d[k],3) for k in fields[:6]},all(gate.values()))
            decision[f"{phase}-{model}"]=votes
    assert len(rows)==40 and len(pairs)==24 and len(checks)==144
    for key,table in (("runs",rows),("cells",cells),("summary",summaries),("paired",pairs),("updates",checks)):
        save(out,key,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")


if __name__=="__main__":
    analyze()
