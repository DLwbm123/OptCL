"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,write,score
import math


def against(directory):
    out=directory/"results"
    rows,changes = [],[]
    for i,job in enumerate(read(directory/"plan.json")["jobs"]):
        m,j=job[1:3]
        f=(directory.parent/"matrix_domain_context_v267"/"results"/f"run-{2*(j-1)+m}.json"
           if j else directory.parent/"matrix_stream_domains_v255"/"results"/f"run-{m}.json")
        x=read(out/f"run-{i}.json")
        y=read(f)
        assert all(x[k]==y[k] for k in ("seed","order","job","model","split","sequence"))
        assert x["stages"][0]["hits"]==y["stages"][0]["hits"]
        assert x["stages"][0]["checks"]["dual"]==y["stages"][0]["checks"]["dual"]
        prev = None
        for t,s in enumerate(x["stages"],1):
            c = s["checks"]
            assert c["context"]==[1.] and len(c["anchors"])==int(t>1)
            cur, = c["curvature"]
            assert math.isfinite(cur) and cur>0.
            if t>1:
                q = dict(zip(c["anchor_fields"],c["anchors"][0],strict=True))
                assert all(math.isfinite(v) for v in q.values())
                assert prev==q["entry"] and q["exit"]==cur and cur>=prev*(1.-1.e-6)
                assert q["steps"]==s["steps"] and q["max_radius"]<1.001
                assert all(q[k]<.001 for k in ("max_station","max_complement","max_common","max_uphill"))
                rows.append(dict(row=i,stage=t,**q))
            prev = cur
        a,b = score(x),score(y)
        changes.append(dict(row=i,model=x["model"],order=x["order"],seed=x["seed"],
                            **{k:a[k]-b[k] for k in a}))
    write(out,"anchor",rows)
    write(out,"against_original",changes)

if __name__=="__main__":
    report(here)
    against(here)
