"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import load,write
from matrix_transfer_v231.analyze import metrics
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    rows,differences = [],[]
    for i,params in enumerate(load(here/"plan.json")["parameters"]):
        ref = load(here.parent/"matrix_dual_v244"/"results"/f"run-{i}.json")
        cur = load(out/f"run-{i}.json")
        assert all(cur[k]==ref[k] for k in ("sequence","split","seed","model","order"))
        assert all(cur["stages"][0][k]==ref["stages"][0][k] for k in ("hits","groups","within"))
        delta = {k:x-metrics(ref)[k] for k,x in metrics(cur).items()}
        differences.append(dict(row=i,**delta))
        last = None
        for t,s in enumerate(cur["stages"],1):
            c = s["checks"]
            mass = c["masses"]
            assert len(c["response"])==1
            a = dict(zip(c["fields"],c["response"][0],strict=True))
            assert all(math.isfinite(v) for v in a.values())
            assert a["max_radius"]<1.001 and a["max_uphill"]<.001
            weight = sum(1.-x[3] for x in c["prior_stats"])
            num = 0.
            for j,(line,(h,v,u)) in enumerate(zip(c["prior_stats"],mass,strict=True)):
                assert abs(v-(line[4]+line[5])/2)<1.e-9 and abs(h+v-u)<1.e-9
                if 0.<line[3]<=.5:
                    assert (not last and h==0.) or (last and h==last[j][2])
                else:
                    assert h==0.
                num += h*(1.-line[3])
            assert abs(a["exposure"]-num/weight)<1.e-6
            assert .9999<=a["gain"]/540<=(1.+params["coefficient"]*a["exposure"])**.5+.0001
            assert a["new_norm"]>=a["base_norm"]-.001
            last = mass
            rows.append(dict(row=i,stage=t,**a,gate=c["dual"][0][1],
                             boundary=c["dual"][0][2],final_norm=c["dual"][0][7]))
    write(out,"pressure",rows)
    write(out,"against_original",differences)
