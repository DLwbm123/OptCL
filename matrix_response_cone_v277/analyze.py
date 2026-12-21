"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,write,score
import math


def audit(s,strict=True):
    c = s["checks"]
    rows=[]
    assert len(c["cone"])==(c["blocks"] if s["stage"]>1 else 0)
    for i,line in enumerate(c["cone"]):
        d = dict(zip(c["cone_fields"],line,strict=True))
        assert d["count"]==s["steps"] and all(math.isfinite(x) for x in line)
        assert d["final"]<=d["energy"]+d["violation"]+1.e-4*max(1.,d["energy"])
        assert d["fallback"]==0.
        a,b=c["prior_stats"][i][:2]
        feasible=max(d[k] for k in ("max_uphill","max_outward","max_feasible"))<.001
        bounded=d["max_bound"]<.01
        if strict:
            assert feasible and bounded
        rows.append(dict(stage=s["stage"],index=i,rows=a,cols=b,**d,
                         feasible=int(feasible),bounded=int(bounded)))
    return rows

if __name__=="__main__":
    report(here)
    out=here/"results"
    records,changes = [],[]
    for i in range(2):
        new=read(out/f"run-{i}.json")
        old=read(here.parent/"matrix_stream_domains_v255"/"results"/f"run-{i}.json")
        assert all(new[k]==old[k] for k in ("job","seed","sequence","order","model","split"))
        assert new["stages"][0]["hits"]==old["stages"][0]["hits"]
        assert new["stages"][0]["checks"]["dual"]==old["stages"][0]["checks"]["dual"]
        a,b=score(new),score(old)
        changes.append(dict(row=i,**{k:a[k]-b[k] for k in a}))
        for j,s in enumerate(new["stages"],1):
            assert s["checks"]["context"]==[1.]
            records.extend(dict(row=i,**d) for d in audit(dict(s,stage=j),strict=False))
    write(out,"cones",records)
    write(out,"against_original",changes)
    failures=[x for x in records if not (x["feasible"] and x["bounded"])]
    print("diagnostic only" if failures else "numerics pass",
          len(failures),"failed matrix-stage certificates of",len(records))
    for x in failures:
        print(*(x[k] for k in ("row","stage","index","rows","cols","max_outward","max_bound")))
    if "--strict" in sys.argv:
        assert not failures
