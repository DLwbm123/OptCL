"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load,prior
from matrix_split_v230.geometry import readout
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_contrast_gram_v274.analyze import records
from statistics import mean


def paired():
    out=here/"results"
    scores,changes,checks=[],[],[]
    original=here.parent/"matrix_contrast_gram_v274"
    params=load(original/"plan.json")["parameters"][0]
    def get(p,i):
        return load(p/"results"/f"run-{i}.json")
    other=here.parent/"matrix_direction_v243"
    for j in (0,1):
        seed=73621+j
        proposed=get(here if j else original,0)
        ref=get(other,1) if j else get(here.parent/"matrix_split_v230",0)
        alternate=get(other,2*j)
        assert proposed["job"][3]==seed and proposed["parameters"]==params
        assert ref["rule"]=="split" and alternate["rule"]=="both"
        selected,rows=records(proposed,ref)
        if j:
            write(out,"eligibility",selected)
            if rows:
                write(out,"gram",rows)
        checks.append(dict(seed=seed,eligible=sum(x["enabled"] for x in selected),
                           steps=sum(r["steps"] for r in rows),valid=sum(r["valid"] for r in rows),
                           active=sum(r["active"] for r in rows),before=sum(r["before"] for r in rows),
                           after=sum(r["after"] for r in rows)))
        current=summary(proposed,transitions(proposed))
        for name,r in (("turn",proposed),("split",ref),("matched",alternate),("FOGO",prior("ten",j,"reference"))):
            assert r["job"][3]==seed
            x=summary(r,transitions(r))
            scores.append(dict(seed=seed,rule=name,**x))
            if r is not proposed:
                changes.append(dict(seed=seed,against=name,**{k:current[k]-v for k,v in x.items()}))
    write(out,"both",scores)
    write(out,"paired",changes)
    write(out,"activity",checks)
    summary_rows=[]
    for rule in ("turn","split","matched","FOGO"):
        part=[r for r in scores if r["rule"]==rule]
        assert len(part)==2
        summary_rows.append(dict(rule=rule,**{k:mean(x[k] for x in part) for k in current}))
    write(out,"means",summary_rows)

if __name__ == "__main__":
    report(here)
    readout(here)
    paired()
