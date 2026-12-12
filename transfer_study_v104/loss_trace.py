"""Descriptive decomposition, after scoring. Never feeds back to a training run."""
from pathlib import Path
from statistics import mean
import sys
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import get,table

KEYS=("seen","within","cross","restricted","outside","future","nll")


def readout(folder,setting,seed,arm):
    record=get(folder/f"{setting}-{seed}-{arm}.json")
    assert record["split"]=="development" and len(record["stages"])==10
    matrix=record["matrices"]["raw"]
    initial=[matrix[i][i] for i in range(9)]
    adjacent=[matrix[i+1][i] for i in range(9)]
    final=matrix[-1][:-1]
    def at(rows,key):
        return mean(v[key] for v in rows)
    prior=at(initial,"within")-at(initial,"seen")
    for label,t in (("acquisition",initial),("one_later",adjacent),("final",final)):
        z={k:at(t,k) for k in KEYS if k in initial[0]}
        loss=at(initial,"seen")-z["seen"]
        local=at(initial,"within")-z["within"]
        extra=z["within"]-z["seen"]-prior
        assert math.isclose(loss,local+extra,abs_tol=1e-9)
        yield dict(arm=arm,seed=seed,when=label,**z,loss=loss,local=local,competition=extra)


def assess(root):
    folder=root/"results"
    cfg=get(root/"lock.json")
    for s in ("language","vision"):
        arms=cfg["arms"]+(cfg["anchors"] if s=="vision" else [])
        rows=[entry for a in arms for _,seed in cfg["pairs"] for entry in readout(folder,s,seed,a)]
        table(folder/(s+"_trace.csv"),rows)
        for a in arms:
            for name in ("acquisition","one_later","final"):
                group=[r for r in rows if r["arm"]==a and r["when"]==name]
                assert len(group)==len(cfg["pairs"])
                print(s,a,name,*[f"{mean(r[k] for r in group):.3f}"
                      for k in ("seen","within","cross","loss","local","competition")])


if __name__=="__main__":
    assess(Path(__file__).resolve().parent)
