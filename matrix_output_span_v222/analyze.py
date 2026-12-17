from pathlib import Path
from evaluation import study, screen


def verify(s,name,seed,rows):
    z = s["checks"]
    assert z["gradient_only"] and z["blocks"]==22 and s["optimizer_history"]==128108
    assert z["mean"]["uphill"]==0 and s["optimizer_history"]==4*sum(
        v["matrices"]*v["columns"] for v in s["profiles"])
    assert all(0<=v["norm"]<=s["stage"]**.5+1.e-4 for v in s["profiles"])
    if s["stage"]>1:
        assert z["violation"]<1.e-4 and z["negative"]<1.e-5
        for j,part in enumerate(z["parts"]):
            assert 0<=part["length"]<=1.0001 and 0<=part["coherence"]<=1
            assert -1.e-4<=part["relative_work"]<=1.0001
            rows.append(dict(seed=seed,rule=name,stage=s["stage"],matrix=j,**part))


def decide(stats,pairs,p):
    r = screen(stats,pairs,p,"span")
    key = "span_minus_scalar"
    d = stats[key]
    evidence = all(x["AP"]>0 for x in pairs if x["contrast"]==key)
    evidence = (evidence and d["AP"]>=p["mechanism_delta"] and d["old"]>0 and
                d["cross"]<0 and min(d["learn"],d["last"])>=-p["tolerance"])
    return dict(primary=r,scalar=screen(stats,pairs,p,"scalar"),mechanism=evidence,
                eligible_for_transfer=r["passed"] and evidence)


def analyze():
    here=Path(__file__).resolve().parent
    return study(here,here.parent/"class_transfer_pair_v221",["span","scalar"],verify,decide)


if __name__=="__main__":
    analyze()
