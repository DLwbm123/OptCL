"""Score complete domain streams, keeping architecture and training seed separate."""
from pathlib import Path
from statistics import mean,stdev
import csv
import json
import sys

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"transfer_matrix_v169"/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

fields=("ap","af","old","learn","last","early","first","steps","state")


def score(x,role,cells):
    tag=dict(model=x["model"],order=x["order"],seed=x["seed"],role=role)
    a={}
    assert len(set(x["sequence"]))==len(x["stages"])==4 and x["split"]=="decision"
    for t,s in enumerate(x["stages"],1):
        assert s["stage"]==t and s["peak"]>0 and s["loop"]>0
        assert s["steps"]==15*dict(photo=9,art_painting=11,sketch=20,cartoon=12)[x["sequence"][t-1]]
        if role=="FOGO":
            assert s["rates"]==[.00005,.00005,.000005]
        else:
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert s["negative"]<.0001 and s["violation"]<.0001
            assert (s["matrices"],s["state"])==((21,126540) if tag["model"]=="cnn" else (52,97536))
        assert len(s["hits"])==len(s["total"])==t
        for j,(h,n) in enumerate(zip(s["hits"],s["total"],strict=True),1):
            assert 0<=h<=n and n==x["stages"][-1]["total"][j-1] and n>0
            a[t,j]=100*h/n
            cells.append(dict(**tag,stage=t,domain=x["sequence"][j-1],task=j,correct=h,total=n))
    return dict(**tag,ap=mean(a[4,j] for j in range(1,5)),old=mean(a[4,j] for j in range(1,4)),
                af=mean(max(a[t,j] for t in range(j,5))-a[4,j] for j in range(1,4)),
                learn=mean(a[i,i] for i in range(1,5)),last=a[4,4],
                early=mean([a[4,1],a[4,2]]),first=a[4,1],
                steps=sum(s["steps"] for s in x["stages"]),state=max(s["state"] for s in x["stages"]))


def reference_row(m,j):
    return read(previous/f"run-4-{m}-{j}-99.json")


def analyze():
    plan=read(here/"plan.json")
    assert plan["frozen"] and plan["rules"]==["drift"]*8 and plan["replay_owner"] is None
    data=[read(out/f"run-{i}.json") for i in range(8)]
    rows,pairs,cells,summaries=[],[],[],[]
    for i,x in enumerate(data):
        m,j,o,r=x["job"]
        assert x["job"]==plan["jobs"][i] and i==m+j*2 and [o,r]==plan["order_seed"][j]
        assert x["rule"]=="drift" and x["device"]==plan["devices"][i]==4
        g=reference_row(m,j)
        assert g["job"]==[m,j,99] and g["phase"]==4
        assert x["model"]==plan["models"][m] and all(g[k]==x[k] for k in
                                     ("order","seed","model","sequence","split"))
        for a,b in zip(g["stages"],x["stages"],strict=True):
            assert all(a[k]==b[k] for k in ("nparam","total","steps"))
        a,b=score(g,"FOGO",cells),score(x,"drift",cells)
        rows.extend([a,b])
        diff={k:b[k]-a[k] for k in fields}
        assert abs(4*diff["ap"]-3*diff["old"]-diff["last"])<1.e-6 and a["steps"]==b["steps"]==780
        pairs.append(dict(model=x["model"],order=o,seed=r,**diff))
    result=dict(rule="drift",results={})
    prior=list(csv.DictReader((previous/"summary-4.csv").open()))
    for name in plan["models"]:
        changes=[v for v in pairs if v["model"]==name]
        for role in ("FOGO","drift","delta"):
            values=changes if role=="delta" else [v for v in rows if v["model"]==name and v["role"]==role]
            assert len(values)==4
            summary=dict(model=name,role=role,n=4,**{k:mean(q[k] for q in values) for k in fields},
                         **{k+"_sd":stdev(q[k] for q in values) for k in fields})
            if role=="FOGO":
                old,=[q for q in prior if q["model"]==name and q["arm"]=="99"]
                assert all(abs(summary[k]-float(old["acc" if k=="ap" else k]))<1.e-6 for k in fields[:7])
            summaries.append(summary)
            print(name,role,{k:round(summary[k],3) for k in fields[:7]})
        d=summaries[-1]
        wins=sum(r["old"]>1.e-8 for r in changes)
        checks=dict(old=d["old"]>=plan["min_old"]-1.e-8,wins=wins>=plan["min_old_wins"],
                    final=d["ap"]>1.e-8,af=d["af"]<-1.e-8,learn=d["learn"]>=-plan["tolerance"]-1.e-8,
                    last=d["last"]>=-plan["tolerance"]-1.e-8)
        result["results"][name]=dict(old_wins=wins,criteria=checks,passed=all(checks.values()))
    result["both"]=all(v["passed"] for v in result["results"].values())
    for key,table in (("runs",rows),("cells",cells),("summary",summaries),("paired",pairs)):
        save(out,key,table)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    analyze()
