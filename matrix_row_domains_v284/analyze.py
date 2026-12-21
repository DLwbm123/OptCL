"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import read,write,score,report
import math


def check_domains(here):
    scores,records=[],[]
    out=here/"results"
    p=read(here.parent/"matrix_row_dual_v276"/"plan.json")
    for i,job in enumerate(read(here/"plan.json")["jobs"]):
        r=read(out/f"run-{i}.json")
        _,m,j,order,seed=job
        folder="matrix_stream_domains_v255" if j==0 else "matrix_domain_context_v267"
        idx=m if j==0 else 2*(j-1)+m
        a=read(here.parent/folder/"results"/f"run-{idx}.json")
        assert r["parameters"]==p["parameters"][m]
        assert all(r[k]==a[k] for k in ("order","sequence","split","seed","model"))
        v=score(a)
        scores.append(dict(row=i,pair=j,**{k:x-v[k] for k,x in score(r).items()}))
        for step,s in enumerate(r["stages"]):
            c=s["checks"]
            assert c["context"]==[1.] and len(c["row_stats"])==int(step==0)
            if step:
                assert "dual" not in c
                continue
            d=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert c["response"][0][0]==0. and all(math.isfinite(x) for x in d.values())
            assert 0.<=d["accepted"]<=d["count"]==s["steps"]
            assert d["peak_bound"]<=.0050001
            assert max(c["response"][0][-1],d["peak_common"],d["peak_violation"])<.001
            records.append(dict(row=i,model=r["model"],pair=j,initial=s["hits"][0],
                                denominator=s["total"][0],final=r["stages"][-1]["hits"][0],
                                max_uphill=c["response"][0][-1],**d))
    write(out,"against_original",scores)
    write(out,"row_balls",records)

if __name__=="__main__":
    report(here)
    check_domains(here)
