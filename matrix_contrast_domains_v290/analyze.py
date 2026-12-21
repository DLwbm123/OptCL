"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,score,write
import math


def audit():
    old=here.parent/"matrix_stream_domains_v255"
    config=read(here.parent/"matrix_contrast_support_v289"/"plan.json")["parameters"][0]
    out=here/"results"
    differences,signals,rows=[],[],[]
    for i in range(2):
        new,ref=[read(p/"results"/f"run-{i}.json") for p in (here,old)]
        assert new["parameters"]==config
        assert all(new[k]==ref[k] for k in ("model","order","sequence","split","seed","job"))
        assert new["stages"][0]["hits"]==ref["stages"][0]["hits"]
        b=score(ref)
        differences.append(dict(row=i,**{k:x-b[k] for k,x in score(new).items()}))
        seen={}
        for t,(s,r) in enumerate(zip(new["stages"],ref["stages"],strict=True),1):
            assert all(s[k]==r[k] for k in ("nparam","total","steps","state"))
            c=s["checks"]
            assert c["context"]==[1.] and len(c.get("dual",[]))==int(t==1)
            assert len(c["pairs"])==len(seen)
            for k,a,b,on in c["observed"]:
                assert k not in seen and t==1 and on==int(b>0. and a<=config["threshold"]*b)
                signals.append(dict(row=i,index=k,common=a,energy=b,enabled=on))
                if on:
                    seen[k]=None
            for rec in c["pairs"]:
                d=dict(zip(c["pair_fields"],rec,strict=True))
                assert all(math.isfinite(x) for x in rec) and d["count"]==s["steps"]
                assert 0.<=d["accepted"]<=d["count"] and 0.<=d["active"]<=d["count"]
                idx=d["index"]
                assert idx in seen and 0<=d["lost"]<=d["pairs"]
                assert seen[idx] is None or abs(seen[idx]-d["initial"])<1.e-5
                assert d["new_work"]>=.8*d["old_work"]-1.e-5
                assert d["after"]<=1.001*d["before"]+1.e-6
                assert max(d["peak_error"],d["peak_violation"],d["peak_excess"])<.001
                seen[idx]=d["final"]
                rows.append(dict(row=i,stage=t,**d))
    for name,data in (("eligibility",signals),("against_original",differences),("pairs",rows)):
        if data:
            write(out,name,data)

if __name__=="__main__":
    report(here)
    audit()
