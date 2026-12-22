"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,score,read,write
import math


def radius_from_peaks(checks,record):
    """Correct the original archived screening radius without changing any run."""
    version=checks.get("epigraph_bound_version",1)
    if version not in (1,2):
        raise ValueError("unknown epigraph certificate")
    # v1 stores maxima of E and E+rounding, with ||d||/b <= E.
    return record["peak_total"]+(record["peak_solve"] if version==1 else 0.)

if __name__=="__main__":
    report(here)
    out=here/"results"
    rows,deltas=[],[]
    for i in (0,1):
        r=read(out/f"run-{i}.json")
        ref=read(here.parent/"matrix_stream_domains_v255"/"results"/f"run-{i}.json")
        assert all(r[k]==ref[k] for k in ("job","model","split","order","seed","sequence"))
        assert r["stages"][0]["hits"]==ref["stages"][0]["hits"]
        for t,(s,a) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
            assert all(s[k]==a[k] for k in ("total","steps","nparam","state"))
            c=s["checks"]
            assert c["context"]==[1.] and len(c.get("dual",[]))==int(t==1)
            assert len(c["epigraph"])==(0 if t==1 else (21,52)[i])
            for j,v in enumerate(c["epigraph"]):
                d=dict(zip(c["epigraph_fields"],v,strict=True))
                assert d["count"]==s["steps"] and all(math.isfinite(x) for x in v)
                assert 0.<=d["history_weight"]<=d["count"] and 0.<=d["accepted"]<=d["count"]
                d["bound_version"]=c.get("epigraph_bound_version",1)
                d["certified_total"]=radius_from_peaks(c,d)
                passed=(max(d[k] for k in ("certified_total","peak_uphill","peak_excess"))<=.001
                        and d["accepted"]>=.99*d["count"])
                rows.append(dict(row=i,stage=t,index=j,**d,passed=int(passed)))
        x=score(ref)
        deltas.append(dict(row=i,**{k:v-x[k] for k,v in score(r).items()}))
    write(out,"epigraph",rows)
    write(out,"against_original",deltas)
    print("passed",sum(d["passed"] for d in rows),"/",len(rows))
