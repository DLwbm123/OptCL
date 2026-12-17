"""Evaluate controls matched in local work and length with an archived training pipeline."""
import json
from pathlib import Path
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
out=here/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

roles=("restore","age","work","length","reference")
fields=("ap","af","old","learn","last","early","first","initial","within_old","gap_old",
        "within_last","gap_last","predicted_first_two","predicted_last","old_to_last",
        "minutes","history_bytes")


def score(r,role,cells,checks):
    tag=dict(model=r["model"],order=r["order"],seed=r["seed"],role=role)
    assert r["phase"]==217 and r["split"]=="development" and len(r["stages"])==10
    a={}
    for t,s in enumerate(r["stages"],1):
        assert s["stage"]==t and s["peak"]>0 and s["loop"]>0 and s["steps"]==540
        assert s["frozen"]==10*(t-1)
        assert len(s["hits"])==len(s["groups"])==len(s["within"])==len(s["total"])==t
        if role!="reference":
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert max(s["proposal_uphill"],s["proposal_violation"],s["max_energy_excess"])<1.e-4
            assert s["matrices"]==(21 if r["model"]=="cnn" else 52)
            assert s["carried"]==(s["matrices"]-1 if t>1 else 0)
            assert s["state"]==(4*s["matrices"] if role=="age" else (291560 if r["model"]=="cnn" else 362592))
            lim,b=s["limits"],s["budget"]
            assert lim["fallback"]==0 and 0<lim["peak_gain"]<=50
            assert abs(b["shared_actual"]+b["fresh_actual"]-s["gradient_work"])<1.e-6
            assert lim["rounding_error"]<1.e-3 and lim["relative_error"]<1.e-9
            if role!="length":
                assert s["work_match"]<1.e-3 and abs(b["ratio"]-1)<1.e-3
            if role!="work":
                assert s["length_match"]<1.e-3
            checks.append(dict(**tag,stage=t,excess=s["max_energy_excess"],
                               work_error=s["work_match"],length_error=s["length_match"],**lim,**b))
        else:
            assert s["rates"]==[5.e-5,5.e-5,5.e-6] and s["state"]>0
            assert s["loaded"]==(r["stages"][t-2]["centers"] if t>1 else None)
            assert all(z["tasks"]==list(range(t)) for z in s["centers"].values())
        for j,(h,k,u,row) in enumerate(zip(s["hits"],s["total"],s["within"],s["groups"],strict=True),1):
            assert 0<=h<=u<=k==sum(row)==500 and h<=row[j-1] and len(row)==t
            a[t,j]=h/5.
            cells.append(dict(**tag,stage=t,task=j,hits=h,total=k,within=u,
                              assigned_first=row[0],assigned_last=row[-1]))
    s=r["stages"][-1]
    older=mean(a[10,j] for j in range(1,10))
    within=mean(s["within"][:-1])/5.
    return dict(**tag,ap=mean(a[10,j] for j in range(1,11)),old=older,
                af=mean(max(a[t,j] for t in range(j,11))-a[10,j] for j in range(1,10)),
                learn=mean(a[j,j] for j in range(1,11)),last=a[10,10],
                early=mean(a[10,j] for j in range(1,6)),first=a[10,1],initial=a[1,1],
                within_old=within,gap_old=within-older,within_last=s["within"][-1]/5.,
                gap_last=s["within"][-1]/5.-a[10,10],
                predicted_first_two=sum(sum(row[:2]) for row in s["groups"])/50.,
                predicted_last=sum(row[-1] for row in s["groups"])/50.,
                old_to_last=sum(row[-1] for row in s["groups"][:-1])/45.,
                minutes=sum(t["loop"] for t in r["stages"])/60.,
                history_bytes=max(t["state"] for t in r["stages"]))


def effect(name,rows,weights):
    first=rows[0]
    assert len(rows)==len(weights) and sum(weights)==0
    assert all(all(r[k]==first[k] for k in ("model","seed","order")) for r in rows)
    d={k:sum(t*r[k] for r,t in zip(rows,weights,strict=True)) for k in fields}
    assert abs(d["ap"]-.9*d["old"]-.1*d["last"])<1.e-5
    return dict(model=first["model"],order=first["order"],seed=first["seed"],role=name,**d)


def analyze():
    plan=read(here/"plan.json")
    assert plan["frozen"] and plan["replay_owner"] is None and plan["match_tol"]==1.e-3
    assert len(plan["jobs"])==20
    data=[read(out/f"run-{i}.json") for i in range(20)]
    for i,r in enumerate(data):
        assert r["job"]==plan["jobs"][i] and r["rule"]==plan["rules"][i] and r["device"]==4
        assert r["model"]==plan["models"][r["job"][1]]
        assert [r["order"],r["seed"]]==plan["pairs"][r["job"][2]]==r["job"][3:]
    rows,paired,summary,checks,cells=[],[],[],[],[]
    decision={}
    for m,model in enumerate(plan["models"]):
        block=[]
        for j in range(2):
            group=[data[4*k+2*j+m] for k in range(5)]
            item={}
            for r,name in zip(group,roles,strict=True):
                assert r["model"]==model and r["rule"]==name and r["job"]==group[0]["job"]
                assert r["split"]==group[0]["split"] and r["sequence"]==group[0]["sequence"]
                for a,b in zip(r["stages"],group[0]["stages"],strict=True):
                    assert all(a[k]==b[k] for k in ("total","steps","nparam","frozen"))
                if name!="reference":
                    assert all(r["stages"][0][k]==group[0]["stages"][0][k] for k in ("hits","within"))
                row=score(r,name,cells,checks)
                item[name]=row
                rows.append(row)
                block.append(row)
            for key in roles[1:]:
                d=effect("minus_"+key,[item["restore"],item[key]],[1,-1])
                paired.append(d)
                block.append(d)
        decisions={}
        for key in dict.fromkeys(r["role"] for r in block):
            sample=[r for r in block if r["role"]==key]
            assert len(sample)==2
            d=dict(model=model,role=key,n=2,**{k:mean(r[k] for r in sample) for k in fields},
                   **{k+"_sd":stdev(r[k] for r in sample) for k in fields})
            summary.append(d)
            if key.startswith("minus_"):
                tests=dict(ap=d["ap"]>=(2. if key=="minus_reference" else plan["min_direction_ap"]),
                           wins=all(r["ap"]>0 for r in sample),old=d["old"]>0,
                           learn=d["learn"]>=-plan["tolerance"],last=d["last"]>=-plan["tolerance"])
                if key=="minus_reference":
                    tests["af"]=d["af"]<0
                decisions[key]=dict(checks=tests,passed=all(tests.values()))
        decision[model]=dict(comparisons=decisions,
                             direction=all(decisions["minus_"+key]["passed"] for key in ("length","work")),
                             count_control=decisions["minus_age"]["passed"],
                             external=decisions["minus_reference"]["passed"])
    for name,table in (("runs",rows),("cells",cells),("checks",checks),("paired",paired),("summary",summary)):
        save(out,name,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    for r in summary:
        print(r["model"],r["role"],*[round(r[k],3) for k in fields[:6]])


if __name__=="__main__":
    analyze()
