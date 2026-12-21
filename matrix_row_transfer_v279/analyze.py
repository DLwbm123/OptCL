"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_row_dual_v276.analyze import analyze
from matrix_transfer_v231.analyze import read,metrics,write
from statistics import mean


def joint():
    rows,summary=[],[]
    for i,model in enumerate(("cnn","transformer")):
        pairs=[]
        for order,new,ref in ((6561,"matrix_row_dual_v276","matrix_competition_v257"),
                              (6562,here.name,"matrix_transfer_context_v265")):
            a,b=[read(here.parent/f/"results"/f"run-{i}.json") for f in (new,ref)]
            assert a["order"]==b["order"]==order and a["seed"]==b["seed"]
            assert a["model"]==b["model"]==model and a["sequence"]==b["sequence"]
            assert a["parameters"]==read(here/"plan.json")["parameters"][i]
            y=metrics(b)
            diff={k:x-y[k] for k,x in metrics(a).items()}
            ok=sum(s["checks"]["row_stats"][0][1] for s in a["stages"])/5400
            pairs.append(dict(**diff,accept=ok))
            rows.append(dict(model=model,order=order,seed=a["seed"],**pairs[-1]))
        summary.append(dict(model=model,**{k:mean(d[k] for d in pairs) for k in pairs[0]}))
    write(here/"results","row_differences",rows)
    write(here/"results","two_orders",summary)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here,"matrix_transfer_context_v265")
    joint()
