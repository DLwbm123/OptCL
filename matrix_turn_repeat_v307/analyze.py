"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
from matrix_turn_control_v296.analyze import records
from statistics import mean


def audit():
    dst=here/"results"
    def read(v,i=0):
        root,=here.parent.glob("*_v"+str(v))
        return load(root/"results"/f"run-{i}.json")
    changes,activity,values=[],[],[]
    for i in (0,1):
        base=read(243,1) if i else read(230)
        turn=read(294 if i else 274)
        alt=read(307 if i else 296)
        assert alt["parameters"]==turn["parameters"] and alt["job"]==turn["job"]
        assert turn["stages"][0]["checks"]["observed"]==alt["stages"][0]["checks"]["observed"]
        seed=73621+i
        assert alt["job"][3]==seed
        selected,rows=records(alt,base)
        if i:
            write(dst,"eligibility",selected)
            write(dst,"control",rows)
        assert rows and sum(d["changed"] for d in rows)>=.99*sum(d["active"] for d in rows)>0
        activity.append(dict(seed=seed,**{k:sum(d[k] for d in rows)
                        for k in ("active","changed","before","targeted","control")}))
        points={}
        for name,r in (("original",base),("turn",turn),("control",alt),("both",read(243,2*i))):
            x=summary(r,transitions(r))
            points[name]=x
            values.append(dict(seed=seed,rule=name,**x))
        for a,b in (("turn","control"),("control","original"),("turn","original"),("control","both")):
            changes.append(dict(seed=seed,rule=a,against=b,**{k:x-points[b][k] for k,x in points[a].items()}))
    write(dst,"paired",changes)
    write(dst,"both",values)
    write(dst,"activity",activity)
    write(dst,"means",[dict(rule=r,**{k:mean(row[k] for row in values if row["rule"]==r)
                                        for k in points[r]}) for r in points])


if __name__=="__main__":
    report(here)
    readout(here)
    audit()
