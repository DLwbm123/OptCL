"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,score,write
import math


def audit():
    old=here.parent/"matrix_stream_domains_v255"
    config=read(here.parent/"matrix_contrast_gram_v274"/"plan.json")["parameters"][0]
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
            assert len(c["gram"])==len(seen)
            for k,a,b,on in c["observed"]:
                assert k not in seen and t==1 and on==int(b>0. and a<=config["threshold"]*b)
                signals.append(dict(row=i,index=k,common=a,energy=b,enabled=on))
                if on:
                    seen[k]=None
            for rec in c["gram"]:
                d=dict(zip(c["gram_fields"],rec,strict=True))
                assert all(math.isfinite(x) for x in rec) and d["steps"]==s["steps"]
                assert 0<=d["saturated"]<=d["active"]<=d["valid"]<=d["steps"]
                idx=d["index"]
                assert idx in seen and (seen[idx] is None or abs(seen[idx]-d["initial"])<1.e-5)
                assert max(v for k,v in d.items() if k.startswith("peak_"))<.001
                seen[idx]=d["final"]
                rows.append(dict(row=i,stage=t,**d))
    for name,data in (("eligibility",signals),("against_original",differences),("gram",rows)):
        if data:
            write(out,name,data)

if __name__=="__main__":
    report(here)
    audit()
