"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report,metrics,read,write
from matrix_split_v230.geometry import readout
import math


def analyze(folder,ref="matrix_row_transfer_v279"):
    out = folder/"results"
    rows,deltas=[],[]
    for i,params in enumerate(read(folder/"plan.json")["parameters"]):
        r=read(out/f"run-{i}.json")
        old=read(folder.parent/ref/"results"/f"run-{i}.json")
        assert all(r[k]==old[k] for k in ("model","order","seed","sequence","split"))
        assert all(s[k]==a[k] for s,a in zip(r["stages"],old["stages"],strict=True)
                   for k in ("total","nparam","steps","frozen"))
        assert all(r["stages"][0][k]==old["stages"][0][k] for k in ("hits","within","groups"))
        refvals=metrics(old)
        deltas.append(dict(row=i,**{k:x-refvals[k] for k,x in metrics(r).items()}))
        for t,s in enumerate(r["stages"],1):
            c=s["checks"]
            old_stage=old["stages"][t-1]
            assert c["context"]==[1.] and len(c["row_stats"])==len(c["dual"])==1
            q=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert q["count"]==s["steps"]==540 and 0<=q["accepted"]<=540
            assert q["peak_bound"]<=params["row_tolerance"]+1.e-7
            assert max(q["peak_violation"],q["peak_common"],c["response"][0][-1])<.001
            assert c["history_bytes"]==old_stage["checks"]["history_bytes"]+c["group_bytes"]
            assert s["state"]==old_stage["state"]
            assert c["group_shapes"]<=1 and len(c["boundary"])<=1
            # These comparisons concern the actual training path and readout counts.
            same=int(all(c[k]==old_stage["checks"][k] for k in ("totals","row_stats","dual")))
            diff=sum(abs(x-y) for x,y in zip(s["within"],old_stage["within"],strict=True))
            d=dict.fromkeys(c["boundary_fields"],0.)
            if c["boundary"]:
                d=dict(zip(c["boundary_fields"],c["boundary"][0],strict=True))
                assert all(math.isfinite(x) for x in d.values())
                assert c["group_bytes"]==16*d["n"]*c["group_shapes"]
                assert 0<=d["accepted"]<=d["tried"]<=d["history"]<=1
                assert d["count_a"]+d["count_b"]<=s["steps"]
                if d["accepted"]:
                    assert d["lo"]>d["spread"] and min(d["current_support"],d["past_support"])>0.
                    assert d["bound"]+d["rounding"]<=params["boundary_tolerance"]
                    assert d["center"]<=params["boundary_tolerance"]
                else:
                    assert d["moved"]==0.
            rows.append(dict(row=i,stage=t,**d,extra_bytes=c["group_bytes"],row_accepted=q["accepted"],
                             row_bound=q["peak_bound"],same_training=same,within_difference=diff))
    write(out,"boundary",rows)
    write(out,"against_original",deltas)



def trace(i):
    raw=read(here/"results"/f"run-{i}.json")
    ref=read(here.parent/"matrix_row_transfer_v279"/"results"/f"run-{i}.json")
    rows=[]
    for t,(a,b) in enumerate(zip(raw["stages"],ref["stages"],strict=True),1):
        c,k=a["checks"],b["checks"]
        assert c["dual_columns"]==k["dual_columns"]
        observed,base=[dict(zip(r["dual_columns"],r["dual"][0],strict=True)) for r in (c,k)]
        diff=[field for field in base if observed[field]!=base[field]]
        equal=c["totals"]==k["totals"] and c["row_stats"]==k["row_stats"]
        size=[x-y for x,y in zip(a["within"],b["within"],strict=True)]
        row=dict(row=i,stage=t,same_step_totals=int(equal),dual_changes="|".join(diff),
                 within_l1=sum(map(abs,size)),within_net=sum(size),
                 all_correct=sum(a["hits"])-sum(b["hits"]),
                 current_correct=a["hits"][-1]-b["hits"][-1])
        row["old_correct"]=row["all_correct"]-row["current_correct"]
        row["old_sent_current"]=sum(x[-1]-y[-1] for x,y in zip(a["groups"][:-1],b["groups"][:-1],strict=True))
        row["current_sent_old"]=b["groups"][-1][-1]-a["groups"][-1][-1]
        row["current_own_wrong"]=-(row["current_sent_old"]+row["current_correct"])
        rows.append(row)
    return rows


def cross():
    import statistics
    data=[]
    curves=[]
    for i in range(2):
        for j,(v,b,r) in enumerate(((314,276,257),(319,279,265))):
            def get(k):
                p,=here.parent.glob("*_v"+str(k))
                return read(p/"results"/f"run-{i}.json")
            new,base,early=map(get,(v,b,r))
            assert new["parameters"]==get(314)["parameters"]
            assert all(new[k]==base[k]==early[k] for k in ("order","seed","split","sequence","model"))
            for t,(s,r0) in enumerate(zip(new['stages'],base['stages'],strict=True),1):
                total=sum(s['total'])
                change=sum(s['hits'])-sum(r0['hits'])
                curves.append(dict(row=i,version=v,reference=b,stage=t,total=total,
                                   hit_change=change,ap_change=100.*change/total))
            scores=metrics(new)
            for name,old,num in (("rows",base,b),("original",early,r)):
                x=metrics(old)
                effects={k:scores[k]-y for k,y in x.items()}
                passed=(effects["ap"]>=.5-1.e-8 and effects["old"]>0. and effects["gap_old"]<0.
                        and effects["within_old"]>=-1.-1.e-8 and min(effects["last"],effects["learn"])>=-2.5-1.e-8
                        and scores["last"]-metrics(early)["last"]>=-2.5-1.e-8)
                data.append(dict(row=i,order=new["order"],seed=new["seed"],version=v,against=name,
                                 reference=num,performance_pass=int(passed) if name=="rows" else "",**effects))
    write(here/"results","effects",data)
    means=[]
    for i in range(2):
        for key in ("rows","original"):
            pair=[r for r in data if r["row"]==i and r["against"]==key]
            means.append(dict(row=i,against=key,pairs=len(pair),
                              **{k:statistics.mean(r[k] for r in pair) for k in scores}))
    write(here/"results","means",means)
    write(here/"results","trajectory",curves)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
    write(here/"results","changes",[r for i in range(2) for r in trace(i)])
    cross()
