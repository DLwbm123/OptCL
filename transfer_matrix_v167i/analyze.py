"""Inspect only the complete crossed design; no pooling of model results."""
import csv
from fractions import Fraction as F
import json
from statistics import mean, stdev
from scoring import (cfg,root,get,names,pair,assess,result_name)


def dump(name,rows):
    with (root/(name+".csv")).open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows({k:round(float(v),9) if isinstance(v,(F,float)) else v
                       for k,v in row.items()} for row in rows)


def trajectory(data):
    n = cfg[data["split"]]["size_eval"]
    ident = dict(model=data["model"],order=data["order"],seed=data["seed"],arm=data["arm"])
    points,trace = [],[]
    for i,info in enumerate(data["stages"]):
        row = info["counts"]
        for j,item in enumerate(row):
            points.append(dict(**ident,stage=i+1,group=j+1,n=n,**item))
        trace.append(dict(**ident,stage=i+1,accuracy=mean(r["seen"] for r in row)*100/n,
                          current=row[-1]["seen"]*100/n,
                          old=mean(r["seen"] for r in row[:-1])*100/n if i else "",
                          steps=info["steps"],loop_seconds=info["loop_seconds"],
                          boundary_seconds=info["boundary_seconds"],
                          peak_mib=info["peak_allocated"]/2**20,state_bytes=info["bytes"]))
    return points,trace


def summarize(model):
    pairs = cfg["official"]["pairs"]
    values = {arm:[] for arm in names}
    cells,trace,summary,streams,diffs,cost = [],[],[],[],[],[]
    identities = {}
    diagnostics = []
    for pos,(o,s) in enumerate(pairs):
        x,y,m,n,d = pair(model,pos)
        if o not in identities:
            identities[o] = x["classes"]
        assert x["classes"]==identities[o]
        for data,row in ((x,m),(y,n)):
            arm = data["arm"]
            values[arm].append(row)
            stages = data["stages"]
            streams.append(dict(model=model,order=o,seed=s,arm=arm,**row))
            cost.append(dict(model=model,order=o,seed=s,arm=arm,device=data["device"],
                        steps=sum(t["steps"] for t in stages),
                        minutes=sum(t["seconds"] for t in stages)/60,
                        training_minutes=sum(t["loop_seconds"] for t in stages)/60,
                        boundary_minutes=sum(t["boundary_seconds"] for t in stages)/60,
                        elapsed_minutes=data["wall_seconds"]/60,
                        state_mib=max(t["bytes"] for t in stages[:-1])/2**20,
                        peak_mib=max(t["peak_allocated"] for t in stages)/2**20))
            p,q = trajectory(data)
            cells.extend(p)
            trace.extend(q)
        diffs.append(dict(model=model,order=o,seed=s,**d))
        for j in range(1,10):
            c = x["stages"][j]["checks"]
            loaded = y["stages"][j]["loaded"]
            diagnostics.append(dict(model=model,order=o,seed=s,stage=j+1,**c,
                 body_centers=loaded["backbone"]["centers"],head_centers=loaded["head"]["centers"]))
    assert len(identities)==2 and len({tuple(sum(x,[])) for x in identities.values()})==2
    for arm,rows in values.items():
        r = dict(model=model,arm=arm,n=len(rows))
        for k in rows[0]:
            vals = [x[k] for x in rows]
            r[k],r[k+"_sd"] = mean(vals),stdev(vals)
        for k in ("minutes","training_minutes","boundary_minutes","elapsed_minutes","state_mib","peak_mib"):
            r[k] = mean(x[k] for x in cost if x["arm"]==arm)
        summary.append(r)
    assert len(cells)==440 and len(trace)==80 and len(diagnostics)==36
    assert sum(r["steps"] for r in cost)==48000
    def contrast(batch):
        return {k:mean(r[k] for r in batch) for k in d}
    margins = []
    for by in ("order","seed"):
        for key in sorted({row[by] for row in diffs}):
            batch = [r for r in diffs if r[by]==key]
            assert len(batch)==2
            margins.append(dict(model=model,by=by,value=key,**contrast(batch)))
    stats = []
    for k in d:
        a = [r[k] for r in diffs]
        sign = -1 if k in ("af","old_lost","new_lost") else 1
        stats.append(dict(model=model,metric=k,mean=mean(a),sd=stdev(a),low=min(a),high=max(a),
                          wins=sum(sign*u>0 for u in a),ties=sum(u==0 for u in a),
                          losses=sum(sign*u<0 for u in a)))
    rows = [{k:r[k] for k in d} for r in diffs]
    return (dict(summary=summary,streams=streams,effects=diffs,cells=cells,stages=trace,cost=cost,
                 margins=margins,contrasts=stats,transfers=diagnostics),assess(rows),identities)


def analyze():
    assert get("check.json")["gate"]=="pass"
    assert cfg["frozen"] and cfg["readout"]=="raw"
    pairs = cfg["official"]["pairs"]
    orders,seeds = map(set,zip(*pairs))
    assert len(orders)==len(seeds)==2 and set(map(tuple,pairs))=={(a,b) for a in orders for b in seeds}
    expected = {result_name(m,i,a) for m in cfg["models"] for i in range(4) for a in names}
    assert len(expected)==16 and {f.name for f in root.glob("record-*.json")}==expected
    combined,results,previous = {},{},None
    for model in cfg["models"]:
        data,verdict,identities = summarize(model)
        if previous is not None:
            assert identities==previous
        previous = identities
        results[model] = verdict
        for key,rows in data.items():
            combined.setdefault(key,[]).extend(rows)
    for name,batch in combined.items():
        dump(name,batch)
    decision = dict(primary=names[0],reference=names[1],official_completed=True,
                    unique_orders=2,unique_seeds=2,results=results,formal_significance_test=False)
    (root/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    from chart import render
    render()


if __name__=="__main__":
    analyze()
