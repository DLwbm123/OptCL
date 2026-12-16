"""Estimate separate contributions without selecting a new test candidate."""
from pathlib import Path
from statistics import mean
import importlib.util
import sys
import json

here = Path(__file__).resolve().parent
out = here/"results"
prior = here.parent/"matrix_signed_response_v185"
ref = here.parent/"hundred_development_v181"
spec = importlib.util.spec_from_file_location("trajectory",prior/"analyze.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
from metrics import read,save,score,compare
arms = ("length","linear")


def verify(s,method):
    z = s["stage"]
    assert s["optimizer_history"] == (source.size["reset"] if z<10 else 0)
    assert len(s["constraints"]) == (0 if z==1 else 5)
    assert len(s["exposure"]) == (0 if z==10 else 5)
    if z>1:
        assert 0<s["checks"]["weight_ratio"]<1.00001
        for c in s["constraints"]:
            assert abs(c["total_response"]-.03)<3.e-6 and c["local"]>=-1.e-7
            if method=="linear":
                assert c["local"]<=c["bound"]*1.001+1.e-7


def analyze():
    plan = read(here/"plan.json")
    old = read(prior/"plan.json")
    assert plan["jobs"]==old["jobs"] and plan["rules"]==list(arms)*2
    assert all(plan[k]==old[k] for k in ("partition","heldout","radius","rate","examples","patches",
                                        "target","devices","source","tolerance"))
    files = [out/f"run-{i}.json" for i in range(4)]
    assert all(p.is_file() for p in files)
    rows = [read(p) for p in files]
    diffs, summary, details, path = [],{},[],[]
    for offset,method in enumerate(arms):
        pairs = []
        for i in (0,2):
            j = i+offset
            x = rows[j]
            base = read(ref/"results"/f"run-{i}.json")
            aim = read(prior/"results"/f"run-{i+1}.json")
            assert x["job"]==aim["job"] and x["info"]==aim["info"] and x["rule"]==method
            assert all(x["stages"][0][k]==aim["stages"][0][k] for k in
                       ("epochs","selected_epoch","lr","masked","all"))
            f = score(aim,old,i+1,[],2,"reset",4,"development",lambda s:source.verify(s,"reset"))
            b = score(x,plan,j,[],2,method,4,"development",lambda s: verify(s,method))
            assert aim["rule"]=="reset"
            diffs.append(dict(subtract=method,seed=f["seed"],**{k:f[k]-b[k] for k in
                         ("ap","old","af","learn","last","first","steps","elapsed_min")}))
            for s in x["stages"][1:]:
                c = s["checks"]
                keys = ("weight_ratio","active","cosine","step_ratio","peak_length_error","retained")
                tag = dict(method=method,seed=f["seed"],stage=s["stage"])
                details.append(dict(**tag,steps=s["steps"],selected=s["selected_step"],
                                    **{k:c.get(k,"") for k in keys}))
                for k,r in enumerate(s["constraints"]):
                    path.append(dict(**tag, matrix=k,local=r["local"],bound=r["bound"],
                               ratio=r["local"]/r["bound"],exceeds=int(r["local"]>r["bound"]*1.001+1.e-7)))
            pairs.append(((i,base,4),(j,x,4)))
        bkg = compare(here,2,pairs,"development",method+"-",method,lambda s:verify(s,method))
        a = [q for q in diffs if q["subtract"]==method]
        check = dict(both=all(q["ap"]>1.e-8 for q in a),ap=mean(q["ap"] for q in a)>=1.-1.e-8,
                     old=mean(q["old"] for q in a)>1.e-8,learn=mean(q["learn"] for q in a)>=-2.5-1.e-8,
                     last=mean(q["last"] for q in a)>=-2.5-1.e-8)
        if method=="length":
            check["matched"] = max(x["peak_length_error"] for x in details if x["method"]==method)<1.e-4
        summary[method]=dict(support=all(check.values()),checks=check,control_against_fogo=bkg,
                             above_bound=sum(z["exceeds"] for z in path if z["method"]==method))
    assert len(details)==36 and len(path)==180
    for k,v in (("reset-minus-control",diffs),("stages",details),("endpoint",path)):
        save(out,k,v)
    summary["selection"]=None
    (out/"decision.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print((out/"reset-minus-control.csv").read_text())


if __name__=="__main__":
    analyze()
