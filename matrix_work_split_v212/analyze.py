"""Read all four interventions and the fixed historical reference at once."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev
import sys

here=Path(__file__).resolve().parent
out=here/"results"
old=here.parent/"transfer_matrix_v169"/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

roles=("full","reserve","natural","combined","previous")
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
        if role!="previous":
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert max(s["proposal_uphill"],s["proposal_violation"],s["max_energy_excess"])<1.e-4
            assert s["rounding_units"]<=1.01 and s["overspend"]<1.e-9 and s["peak_multiplier"]<=2.
            assert s["matrices"]==(21 if r["model"]=="cnn" else 52)
            assert s["carried"]==(s["matrices"]-1 if t>1 else 0)
            assert s["state"]==(291560 if r["model"]=="cnn" else 362592)
            al=s["allocation"]
            assert abs(al["carried_actual"]+al["fresh_actual"]-s["gradient_work"])<1.e-6
            if role in ("full","natural") or t==1:
                assert al["factor"]==1 and s["peak_multiplier"]==1
            if t>1:
                assert 1.<=al["factor"]<=2.
                checks.append(dict(**tag,stage=t,excess=s["max_energy_excess"],rounding=s["rounding_units"],
                                   overspend=s["overspend"],factor_max=s["peak_multiplier"],
                                   **al,**s["proposal"]))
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
    assert plan["frozen"] and plan["replay_owner"] is None and len(plan["jobs"])==16
    raw=[read(out/f"run-{i}.json") for i in range(16)]
    lookup={}
    for i,r in enumerate(raw):
        phase,m,j,o,s=r["job"]
        assert plan["jobs"][i]==r["job"] and phase==1 and r["device"]==plan["devices"][i]==4
        assert plan["rules"][i]==r["rule"] and plan["models"][m]==r["model"]
        assert r["order"]==o and r["seed"]==s
        lookup[m,j,r["rule"]]=r
    assert len(lookup)==16
    rows,pairs,checks,cells,summary=[],[],[],[],[]
    decision={}
    prev=list(csv.DictReader((old/"summary-1.csv").open()))
    for m,model in enumerate(plan["models"]):
        block=[]
        for j in range(2):
            archive=read(old/f"run-1-{m}-{j}-1.json")
            assert archive["job"]==[m,j,1] and archive["rule"]=="previous"
            group=[lookup[m,j,k] for k in roles[:-1]]+[archive]
            for r in group:
                assert all(r[k]==archive[k] for k in ("phase","model","order","seed","sequence","split"))
                for a,b in zip(r["stages"],archive["stages"],strict=True):
                    assert all(a[k]==b[k] for k in ("nparam","frozen","total","steps"))
            for a,b in ((0,1),(2,3)):
                assert all(group[a]["stages"][0][k]==group[b]["stages"][0][k] for k in ("hits","within","total"))
            data=[score(r,key,cells,checks) for r,key in zip(group,roles,strict=True)]
            rows.extend(data)
            contrasts=[effect(k,data,v) for k,v in (
                ("reserve_minus_full",[-1,1,0,0,0]),("natural_minus_full",[-1,0,1,0,0]),
                ("combined_minus_natural",[0,0,-1,1,0]),("combined_minus_reserve",[0,-1,0,1,0]),
                ("interaction",[1,-1,-1,1,0]),("combined_minus_full",[-1,0,0,1,0]),
                ("combined_minus_previous",[0,0,0,1,-1]),("previous_minus_full",[-1,0,0,0,1]))]
            pairs.extend(contrasts)
            block.extend(data+contrasts)
        means={}
        for key in dict.fromkeys(r["role"] for r in block):
            sample=[r for r in block if r["role"]==key]
            assert len(sample)==2
            result=dict(model=model,role=key,n=2,**{k:mean(r[k] for r in sample) for k in fields},
                        **{k+"_sd":stdev(r[k] for r in sample) for k in fields})
            summary.append(result)
            means[key]=result
        orig,=[r for r in prev if r["model"]==model and r["arm"]=="1"]
        assert all(abs(float(orig["acc" if k=="ap" else k])-means["previous"][k])<1.e-6
                   for k in ("ap","af","old","learn","last","first","within_old","gap_old"))
        x=means["combined_minus_full"]
        y=means["combined_minus_previous"]
        tol=plan["tolerance"]
        tests=dict(ap_gain=x["ap"]>=plan["min_ap_gain"],
                   paired=all(r["ap"]>0 for r in block if r["role"]=="combined_minus_full"),
                   retention=x["old"]>0,near_old=y["ap"]>=-tol,forgetting=y["af"]<=tol,
                   learn=y["learn"]>=-tol,last=y["last"]>=-tol)
        decision[model]=dict(conditions=tests,pass_model=all(tests.values()))
    decision["advance"]=all(decision[k]["pass_model"] for k in plan["models"])
    for name,data in (("runs",rows),("paired",pairs),("checks",checks),("cells",cells),("summary",summary)):
        save(out,name,data)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    for r in summary:
        print(r["model"],r["role"],*[round(r[k],2) for k in fields[:6]])


if __name__=="__main__":
    analyze()
