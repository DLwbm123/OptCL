"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,score,source,write
from statistics import mean,median_low
import math


def paired():
    root = here.parent
    target = read(root/"matrix_transfer_context_v265"/"plan.json")["parameters"][0]
    base = {k:v for k,v in target.items() if k not in ("condition","coefficient")}
    plan = read(here/"plan.json")
    assert plan["jobs"]==[[4,m,j,*plan["pairs"][j]] for j in (1,2,3) for m in (0,1)]
    out = here/"results"
    effects,values,checks,domains = [],[],[],[]
    for j,(order,seed) in enumerate(plan["pairs"]):
        for m in (0,1):
            path = (out/f"run-{2*(j-1)+m}.json" if j else
                    root/"matrix_stream_domains_v255"/"results"/f"run-{m}.json")
            r = read(path)
            assert r["parameters"]==(target if j else base)
            assert (r["order"],r["seed"])==(order,seed)
            tag = dict(model=r["model"],order=order,seed=seed)
            for t,s in enumerate(r["stages"],1):
                c = s["checks"]
                expected = min(1.,target["prior"]*median_low(x[2] for x in c["prior_stats"]))
                active = c.get("dual",[])
                assert len(active)==int(t==1 and expected>0)
                if j:
                    assert abs(c["context"][0]-expected)<1.e-6
                    assert len(c["response"])==len(active)
                    assert len(c["masses"])==c["blocks"]
                    for a in c["response"]:
                        assert all(math.isfinite(x) for x in a)
                        assert a[0]==0. and a[1]==s["steps"] and a[4]==0.
                        assert a[-2]<1.001 and a[-1]<.001
                else:
                    assert expected==1.
                checks.append(dict(**tag,stage=t,context=expected,active=len(active),
                                   exposure=(c["response"][0][0] if j and active else "")))
            old = read(root/"matrix_dual_transfer_v210"/"results"/f"run-{2*j+m}.json")
            ref = read(source/"results"/f"run-4-{m}-{j}-99.json")
            metrics = score(r)
            for name,other in (("adaptive",r),("FOGO",ref),("v209",old)):
                assert all(r[k]==other[k] for k in ("seed","sequence","split","model","order"))
                assert all(a[k]==b[k] for a,b in zip(r["stages"],other["stages"],strict=True)
                           for k in ("nparam","total","steps"))
                q = score(other)
                values.append(dict(**tag,rule=name,**q))
                for pos,domain in enumerate(other["sequence"]):
                    stream = other["stages"]
                    n = stream[-1]["total"][pos]
                    entry = 100*stream[pos]["hits"][pos]/n
                    end = 100*stream[-1]["hits"][pos]/n
                    domains.append(dict(**tag,rule=name,position=pos+1,domain=domain,
                                        learn=entry,final=end,drop=entry-end))
                if other is not r:
                    effects.append(dict(**tag,against=name,**{k:metrics[k]-q[k] for k in q}))
    results = []
    for model in plan["models"]:
        for group,indices in (("new",(1,2,3)),("all",range(4)),("order2",(0,1)),("order3",(2,3))):
            cases = {tuple(plan["pairs"][j]) for j in indices}
            for key,rows,labels in (("rule",values,("adaptive","FOGO","v209")),
                                    ("against",effects,("FOGO","v209"))):
                for label in labels:
                    items = [x for x in rows if x["model"]==model and x[key]==label
                             and (x["order"],x["seed"]) in cases]
                    assert len(items)==len(cases)
                    ap = [x["ap"] for x in items]
                    results.append(dict(model=model,group=group,source=key,name=label,n=len(items),
                                        **{k:mean(x[k] for x in items) for k in metrics},
                                        low=min(ap),high=max(ap),
                                        wins=sum(x>0 for x in ap) if key=="against" else ""))
    for key,rows in (("paired",effects),("all_runs",values),("context",checks),("summary",results),
                     ("by_domain",domains)):
        write(out,key,rows)

if __name__=="__main__":
    report(here)
    paired()
