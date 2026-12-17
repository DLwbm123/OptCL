"""Evaluate the accepted finite writes against an unchanged second arm."""
import json
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
out=here/"results"
ref=here.parent/"hundred_development_v181"
last=here.parent/"matrix_dual_hundred_v211"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import compare,score,read,save


previous=here.parent/"matrix_trace_sketch_v216"


def verify(s):
    if "decisions" in s:
        d=s["decisions"]
        assert d["observed"]==(s["steps"]*5 if s["stage"]>1 else 0)
        assert 0<=d["over_one_percent"]<=d["blocked"]<=d["observed"]
        assert 0<=s["actual_excess"]<.01 and 0<=s["pre_guard_excess"]
        if s["stage"]>1:
            assert d["proposed_work"]>0
        if s["pre_guard_excess"]>.01:
            assert d["over_one_percent"]>0
    else:
        assert s["actual_excess"]==0

    z=s["checks"]
    assert z["gradient_only"] and z["mean"]["uphill"]==0
    assert s["history_step"]==s["selected_step"]<=s["steps"]
    assert s["optimizer_history"]==s["proposed_size"]>0
    assert s["max_excess"]<1.e-4 and s["trace_error"]<1.e-8
    assert s["rounding_units"]<=1.01 and s["actual_excess"]<.01
    assert s["carried"]==(5 if s["stage"]>1 else 0)
    assert (s["entry_bytes"]>0)==(s["stage"]>1)
    if s["stage"]>1:
        assert z["negative"]<1.e-4 and z["violation"]<1.e-4 and len(z["parts"])==6
        assert abs(z["scale"]-.03)<1.e-12
        for v in z["parts"]:
            assert 0<=v["active"]<=1 and 0<=v["ratio"]<1.001
            assert 0<=v["line_mass"]<=1.001 and 0<=v["quad"]<=1.001


def analyze():
    plan=read(here/"plan.json")
    assert plan["frozen"] and plan["rules"]==["total"]*2 and plan["trace"]==.03
    assert plan["replay_owner"] is None
    cfg=read(ref/"plan.json")
    assert all(cfg[k]==plan[k] for k in ("source","partition","heldout","rate","target","tolerance","ap_gain"))
    before=read(previous/"plan.json")
    assert plan["start"]==before["start"] and plan["seconds"]==before["seconds"]
    assert plan["reused_line"]==[2,3] and plan["energy_ratio_limit"]==1.
    assert not read(previous/"results"/"decision.json")["scored"]
    data=[read(out/f"run-{i}.json") for i in range(2)]
    data.extend(read(previous/"results"/f"run-{i}.json") for i in plan["reused_line"])
    guards=[]
    for i,x in enumerate(data):
        assert x["rule"]==before["rules"][i] and x["job"]==before["jobs"][i]
        for s in x["stages"]:
            assert ("decisions" in s)==(i<2)
            verify(s)
            if i<2:
                guards.append(dict(seed=x["job"][3],stage=s["stage"],
                                   before=s["pre_guard_excess"],after=s["actual_excess"],**s["decisions"]))
    save(out,"writeback",guards)
    results,values,parts,audit,diffs={},dict(),[],[],[]
    fields=("ap","af","old","learn","last","first","steps")
    for method,offset in (("total",0),("line",2)):
        pairs=[]
        for j,(i,k) in enumerate(zip(plan["baseline"],plan["uniform"],strict=True)):
            g,u=[read(ref/"results"/f"run-{a}.json") for a in (i,k)]
            v=read(last/"results"/f"run-{j}.json")
            r=data[j+offset]
            assert r["info"]==u["info"]==v["info"]==g["info"]
            assert r["job"]==u["job"]==v["job"]==plan["jobs"][j] and r["rule"]==method
            keys=("masked","all","selected_epoch","selected_step","steps","lr")
            assert all(r["stages"][0][q]==u["stages"][0][q] for q in keys)
            for x in r["stages"]:
                audit.append(dict(method=method,seed=r["job"][3],**{q:x[q] for q in
                        ("stage","history_step","steps","entry_bytes","optimizer_history","max_excess",
                         "actual_excess","trace_error","rounding_units")}))
                if x["stage"]>1:
                    for idx,part in enumerate(x["checks"]["parts"]):
                        parts.append(dict(method=method,seed=r["job"][3],stage=x["stage"],matrix=idx,**part))
            y=score(r,plan,j,[],2,method,4,"development",verify)
            values[method,j]=y
            t=v["stages"]
            a=[s["masked"] for s in t]
            old=dict(ap=100*mean(a[-1]),old=100*mean(a[-1][:-1]),first=100*a[-1][0],last=100*a[-1][-1],
                     learn=100*mean(z[-1] for z in a),steps=sum(s["steps"] for s in t),
                     af=100*mean(max(a[b][j] for b in range(j,10))-a[-1][j] for j in range(9)))
            diffs.append(dict(method=method,seed=y["seed"],**{q:y[q]-old[q] for q in fields}))
            pairs.append(((i,g,4),(j,r,4)))
        res=compare(here,2,pairs,"development",method+"-",method,verify)
        res["above_full"]=all(z["ap"]>1.e-8 for z in diffs if z["method"]==method)
        res["eligible"]=res["passed"] and res["above_full"]
        results[method]=res
    pair=[dict(seed=values["line",j]["seed"],**{q:values["total",j][q]-values["line",j][q]
                                               for q in fields}) for j in range(2)]
    for f,r in (("work",parts),("audit",audit),("vs-full",diffs),("total-minus-line",pair)):
        save(out,f,r)
    eligible=[k for k in ("total","line") if results[k]["eligible"]]
    if len(eligible)==2:
        selected="total" if mean(x["ap"] for x in pair)>plan["delta"] else "line"
    else:
        selected=eligible[0] if eligible else None
    result=dict(selection=selected,decisions=results)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    analyze()
