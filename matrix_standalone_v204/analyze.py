"""Score locked, complete ten-stage records. No candidate selection."""
from pathlib import Path
from statistics import mean,stdev
import json
import sys

here=Path(__file__).resolve().parent
root=here.parent
out=here/"results"
reference=root/"transfer_matrix_v168"/"results"
sys.path.insert(0,str(root/"cifar_transfer_v180"))
from metrics import read,save

fields=("ap","af","old","learn","last","early","first","old_within","early_within","steps","state")


def score(record,role,cells):
    tag=dict(model=record["model"],order=record["order"],seed=record["seed"],role=role)
    stages=record["stages"]
    assert len(stages)==10 and record["split"]=="development"
    y,w={},{}
    for t,s in enumerate(stages,1):
        assert s["stage"]==t and s["frozen"]==10*(t-1) and s["steps"]==540
        assert s["peak"]>0 and s["loop"]>0
        if role=="FOGO":
            assert s["rates"]==[5.e-5,5.e-5,5.e-6]
        else:
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert s["negative"]<1.e-4 and s["violation"]<1.e-4
            assert (s["matrices"],s["state"])==((21,126540) if tag["model"]=="cnn" else (52,97536))
        assert len(s["groups"])==len(s["seen"])==len(s["within"])==t
        for j,(hits,within,groups) in enumerate(zip(s["seen"],s["within"],s["groups"],strict=True),1):
            assert len(groups)==t and sum(groups)==500 and hits<=groups[j-1]
            assert 0<=hits<=within<=500
            y[t,j]=hits/5
            w[t,j]=within/5
            cells.append(dict(**tag,stage=t,group=j,correct=hits,within=within,total=500))
    return dict(**tag,ap=mean(y[10,j] for j in range(1,11)),
                af=mean(max(y[t,j] for t in range(j,11))-y[10,j] for j in range(1,10)),
                old=mean(y[10,j] for j in range(1,10)),learn=mean(y[j,j] for j in range(1,11)),
                last=y[10,10],early=mean(y[10,j] for j in range(1,6)),first=y[10,1],
                old_within=mean(w[10,j] for j in range(1,10)),early_within=mean(w[10,j] for j in range(1,6)),
                steps=sum(x["steps"] for x in stages),state=max(x["state"] for x in stages))


def reference_row(m,i):
    return read(reference/f"run-5-{m}-{i}-99.json")


def analyze():
    plan=read(here/"plan.json")
    selection=read(root/"matrix_gradient_profile_v203"/"results"/"decision.json")["selection"]
    mode=selection or "drift"
    assert plan["frozen"] and plan["rules"]==["locked"]*8
    assert plan["order_seed"]==[[o,s] for o in (6231,6232) for s in (492101,492102)]
    data=[read(out/f"run-{i}.json") for i in range(8)]
    rows,pairs,cells,summaries=[],[],[],[]
    for i,x in enumerate(data):
        m,pos,order,seed=x["job"]
        assert x["job"]==plan["jobs"][i] and pos*2+m==i
        assert x["rule"]=="locked" and x["mode"]==mode and x["device"]==plan["devices"][i]==4
        prior=reference_row(m,pos)
        assert prior["job"]==[m,pos,99] and prior["order"]==order and prior["seed"]==seed
        assert x["model"]==plan["models"][m] and all(x[k]==prior[k] for k in
                                                    ("classes","order","seed","model","split"))
        a,b=score(prior,"FOGO",cells),score(x,mode,cells)
        rows.extend((a,b))
        diff={k:b[k]-a[k] for k in fields}
        assert abs(10*diff["ap"]-9*diff["old"]-diff["last"])<1.e-6
        pairs.append(dict(model=x["model"],order=order,seed=seed,**diff))
    result=dict(rule=mode,selected_by_parent=bool(selection),results={})
    for name in plan["models"]:
        changes=[v for v in pairs if v["model"]==name]
        for role in ["FOGO",mode,"delta"]:
            values=changes if role=="delta" else [v for v in rows if v["model"]==name and v["role"]==role]
            assert len(values)==4
            summary=dict(model=name,role=role,n=len(values),
                         **{k:mean(q[k] for q in values) for k in fields},
                         **{k+"_sd":stdev(q[k] for q in values) for k in fields})
            summaries.append(summary)
            print(name,role,{k:round(summary[k],3) for k in fields[:8]})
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
