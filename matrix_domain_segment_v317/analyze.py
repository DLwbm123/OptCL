"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,score,read,write
import math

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
            assert c["endpoint_clock"]==s["steps"] and not c["before_readout"]
            assert len(c["segment"])==(0 if t==1 else c["blocks"])
            for j,v in enumerate(c["segment"]):
                d=dict(zip(c["segment_fields"],v,strict=True))
                assert [d["m"],d["n"]]==c["prior_stats"][j][:2]
                assert all(math.isfinite(x) for x in v)
                peak=max(d[k] for k in ("bound","excess","increase"))
                assert d["accepted"]==int(peak<=r["parameters"]["endpoint_tolerance"])
                assert 0.<=d["radius"]<=min(d["length"],d["contrast"])+1.e-12
                assert d["cosine"]>=-1.e-12 and d["cosine"]<=1.+1.e-12
                if d["accepted"]:
                    assert d["moved"]<=d["radius"]+d["length"]*d["excess"]+1.e-12
                    check=d["old_at_end"]+d["new_at_end"]+d["moved"]**2
                    assert math.isclose(check,d["cost"],abs_tol=1.e-10,rel_tol=1.e-9)
                else:
                    assert d["moved"]==0.
                rows.append(dict(row=i,stage=t,index=j,**d,ratio=d["moved"]/max(1.e-30,d["length"])))
        x=score(ref)
        deltas.append(dict(row=i,**{k:v-x[k] for k,v in score(r).items()}))
    write(out,"segment",rows)
    write(out,"against_original",deltas)
    print("passed",sum(d["accepted"] for d in rows),"/",len(rows))
