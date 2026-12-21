"""Check and summarize the two low-rank statistics saved at each task boundary."""
import json
import math
from statistics import mean,median
from matrix_stream_v229.analyze import write


def readout(folder):
    plan = json.loads((folder/"plan.json").read_text())
    dst = folder/"results"
    rows = []
    for i,job in enumerate(plan["jobs"]):
        r = json.loads((dst/f"run-{i}.json").read_text())
        assert r["job"] == job
        for t,s in enumerate(r["stages"],1):
            checks = s["checks"]
            data = checks["prior_stats"]
            assert len(data)==checks["blocks"] and checks["prior_columns"][:4]==["rows","cols","score","scale"]
            columns = dict(zip(checks["prior_columns"],zip(*data,strict=True),strict=True))
            assert all(math.isfinite(v) for row in data for v in row)
            for m,n,z,c,l,h,raw,a,left,right in data:
                assert z>=0 and 0<c<=1 and 0<=raw<=1+1.e-5 and -1.00001<=a<=1.00001
                assert 0<=l<=raw+1.e-5 and 0<=h<=raw+1.e-5
                assert 0<=left<=t+1.e-4 and 0<=right<=t+1.e-4
            totals = checks["totals"]
            removed = totals["removed_sq"]/max(1.e-30,totals["proposed_sq"])
            row = dict(row=i,rule=r["rule"],seed=r.get("seed",job[3]),task=t,matrices=len(data),
                       median_scale=median(columns["scale"]),min_scale=min(columns["scale"]),
                       median_agreement=median(columns["agreement"]),negative=sum(v<0 for v in columns["agreement"]),
                       projected=mean(columns["raw"]),reliable_left=mean(columns["left"]),
                       reliable_right=mean(columns["right"]),mass_left=mean(columns["carried_left"]),
                       mass_right=mean(columns["carried_right"]),correction_squared_ratio=removed,
                       uphill_frequency=totals["uphill"]/totals["count"],
                       mean_uphill_size=totals["relative_uphill_sum"]/totals["count"])
            rows.append(row)
    write(dst,"geometry",rows)
    return rows
