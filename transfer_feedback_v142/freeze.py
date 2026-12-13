"""Fit only to the preceding experiment, never to v142."""
from pathlib import Path
import sys,json
import numpy as np
src=Path("../transfer_state_v141")
sys.path.insert(0,str(src.resolve()))
from analysis_core import ridge

def fit():
    training=[json.loads((src/"results"/("pair-%02d.json"%i)).read_text()) for i in range(1,10)]
    cfg=json.loads(Path("lock.json").read_text())
    assert not {p["order"] for p in training}.intersection(pair[0] for pair in cfg["pairs"])
    grams=[np.array(p["forecasts"][str(cfg["window"])]) for p in training]
    models=dict(carry=None,D=[0],DM=[0,2],DMV=[0,2,3],DCMV=[0,1,2,3])
    return {k:([1.,0.,0.,0.] if ix is None else ridge(grams,ix,cfg["ridge"]).tolist()) for k,ix in models.items()}

if __name__=="__main__":
    p=Path("coefficients.json")
    weights=fit()
    if p.exists():
        ref=json.loads(p.read_text())
        for model,c in weights.items():
            assert np.allclose(ref[model],c,atol=1.e-10)
    else:
        p.write_text(json.dumps(weights,indent=2)+"\n")
    print(weights)
