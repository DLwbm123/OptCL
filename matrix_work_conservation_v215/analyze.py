"""Score a preregistered 2 by 2 decomposition of history mass and matrix work."""
import json
from pathlib import Path
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
out=here/"results"
old=here.parent/"transfer_matrix_v169"/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

roles=("full","previous","combined","natural","average","restore","average_restore")
fields=("ap","af","old","learn","last","early","first","initial","within_old","gap_old",
        "within_last","gap_last","predicted_first_two","predicted_last","old_to_last",
        "minutes","history_bytes")


def score(r,role,cells,checks):
    tag=dict(model=r["model"],order=r["order"],seed=r["seed"],role=role)
    assert r["phase"]==1 and r["split"]=="development" and len(r["stages"])==10
    a={}
    for t,s in enumerate(r["stages"],1):
        assert s["stage"]==t and s["peak"]>0 and s["loop"]>0 and s["steps"]==540
        assert s["frozen"]==10*(t-1)
        assert len(s["hits"])==len(s["groups"])==len(s["within"])==len(s["total"])==t
        if role in ("average","restore","average_restore"):
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert max(s["proposal_uphill"],s["proposal_violation"],s["max_energy_excess"])<1.e-4
            assert s["matrices"]==(21 if r["model"]=="cnn" else 52)
            assert s["carried"]==(s["matrices"]-1 if t>1 else 0)
            assert s["state"]==(291560 if r["model"]=="cnn" else 362592)
            lim,b=s["limits"],s["budget"]
            assert lim["fallback"]==0 and 0<lim["peak_gain"]<=50
            assert abs(b["shared_actual"]+b["fresh_actual"]-s["gradient_work"])<1.e-6
            assert lim["rounding_error"]<1.e-4 and lim["relative_error"]<1.e-9
            if role=="average" or t==1:
                assert lim["peak_gain"]==1.
            if role!="average":
                assert abs(b["ratio"]-1)<1.e-4
            if t>1:
                checks.append(dict(**tag,stage=t,excess=s["max_energy_excess"],**lim,**b,**s["proposal"]))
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
    assert plan["rules"]==["average"]*4+["restore"]*4+["average_restore"]*4
    assert plan["frozen"] and plan["replay_owner"] is None and plan["work_tol"]==1.e-4
    prev=here.parent/"matrix_work_split_v212"/"results"
    data=[read(out/f"run-{i}.json") for i in range(12)]
    rows,cells,checks,paired,summary=[],[],[],[],[]
    decision={}
    for m,model in enumerate(plan["models"]):
        block=[]
        for j in range(2):
            i=2*j+m
            group=[read(prev/f"run-{i}.json"),read(old/f"run-1-{m}-{j}-1.json"),
                   read(prev/f"run-{i+12}.json"),read(prev/f"run-{i+8}.json")]
            for k in (i,i+4,i+8):
                z=data[k]
                assert z["job"]==plan["jobs"][k] and z["device"]==plan["devices"][k]==4
                assert z["rule"]==plan["rules"][k]
                group.append(z)
            scored={}
            for r,name in zip(group,roles,strict=True):
                assert r["rule"]==name and r["model"]==model
                assert all(r[k]==group[0][k] for k in ("phase","model","order","seed","sequence","split"))
                for a,b in zip(r["stages"],group[0]["stages"],strict=True):
                    assert all(a[t]==b[t] for t in ("steps","nparam","frozen","total"))
                if name in roles[2:]:
                    assert r["stages"][0]["hits"]==group[3]["stages"][0]["hits"]
                scored[name]=score(r,name,cells,checks)
            rows.extend(scored.values())
            block.extend(scored.values())
            for a,b in (("average","natural"),("restore","natural"),("average_restore","average"),
                        ("average_restore","restore"),("average_restore","full"),
                        ("average_restore","combined"),("average_restore","previous")):
                row=effect(a+"_minus_"+b,[scored[a],scored[b]],[1,-1])
                paired.append(row)
                block.append(row)
            row=effect("interaction",[scored[r] for r in roles[3:]],[1,-1,-1,1])
            paired.append(row)
            block.append(row)
        means={}
        for k in dict.fromkeys(r["role"] for r in block):
            sample=[r for r in block if r["role"]==k]
            assert len(sample)==2
            means[k]=dict(model=model,role=k,n=2,**{f:mean(x[f] for x in sample) for f in fields},
                          **{f+"_sd":stdev(x[f] for x in sample) for f in fields})
            summary.append(means[k])
        x,y,z=[means["average_restore_minus_"+k] for k in ("full","previous","combined")]
        tol=plan["tolerance"]
        tests=dict(ap=x["ap"]>=plan["min_ap_gain"],
                   paired=all(r["ap"]>0 for r in block if r["role"]=="average_restore_minus_full"),
                   old=x["old"]>0,near_previous=y["ap"]>=-tol,forgetting=y["af"]<=tol,
                   learn=y["learn"]>=-tol,last=y["last"]>=-tol,
                   more_learn=z["learn"]>0,more_last=z["last"]>0,near_combined=z["ap"]>=-tol)
        decision[model]=dict(conditions=tests,pass_model=all(tests.values()))
    decision["advance"]=all(decision[k]["pass_model"] for k in plan["models"])
    for name,table in (("runs",rows),("cells",cells),("checks",checks),("paired",paired),("summary",summary)):
        save(out,name,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    for r in summary:
        if r["role"] in roles or r["role"]=="interaction":
            print(r["model"],r["role"],*[round(r[k],3) for k in fields[:6]])


if __name__=="__main__":
    analyze()
