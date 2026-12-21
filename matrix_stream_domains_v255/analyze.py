"""Compare the four-domain outcome with frozen controls."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.analyze import report,read,score,write

if __name__=="__main__":
    report(here)
    out = here/"results"
    other = here.parent/"matrix_domains_v245"/"results"
    plan = read(here.parent/"matrix_dual_v244"/"plan.json")
    contrasts,active = [],[]
    for i in range(2):
        q = read(out/f"run-{i}.json")
        ref = read(other/f"run-{i}.json")
        assert q["parameters"]==plan["parameters"][i]
        assert all(q[k]==ref[k] for k in ("job","model","split","order","seed","sequence"))
        for t,(s,r) in enumerate(zip(q["stages"],ref["stages"],strict=True)):
            assert all(s[k]==r[k] for k in ("nparam","total","steps"))
            c = s["checks"]
            if t:
                assert "dual" not in c
            for line in c.get("dual",[]):
                active.append(dict(row=i,task=t+1,**dict(zip(c["dual_columns"],line,strict=True))))
        a,b = score(q),score(ref)
        contrasts.append(dict(row=i,model=q["model"],**{k:a[k]-b[k] for k in a}))
    write(out,"versus_pooled",contrasts)
    if active:
        write(out,"dual",active)
