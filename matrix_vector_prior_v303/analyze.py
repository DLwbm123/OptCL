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
        for t,(s,a) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
            assert all(s[k]==a[k] for k in ("total","steps","nparam","state"))
            c=s["checks"]
            assert c["context"]==[1.] and len(c["vectors"])>0
            for j,line in enumerate(c["vectors"]):
                v=dict(zip(c["vector_fields"],line,strict=True))
                assert all(math.isfinite(x) for x in line)
                assert 0.<v["old"]<=1. and v["count"]==s["steps"]
                assert min(v["work"],v["scaled_work"],v["sq"],v["scaled_sq"])>=0.
                rows.append(dict(row=i,stage=t,index=j,**v))
        x=score(ref)
        deltas.append(dict(row=i,**{k:v-x[k] for k,v in score(r).items()}))
    # Retain the tiny scaled squared lengths before forming cumulative ratios.
    import csv
    with (out/"vectors.csv").open("w",newline="") as f:
        table=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    write(out,"against_original",deltas)
