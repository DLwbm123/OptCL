"""Independent closure checks and exploratory change-only forecasts from stored Grams."""
from analyze import decode,weights,out,save,distances
import json,numpy as np

basis=np.eye(4)
v=np.stack([*basis,basis.sum(0)])
z=decode(v@v.T)
assert np.isclose(z["direct"],2**.5) and z["drift"]==2 and np.isclose(z["proj_F"],.25)
# Equal and opposite changes have zero direct effect.
v[2]=-v[1]
v[4]=v[:4].sum(0)
assert decode(v@v.T)["direct"]==0

rows=[]
for i in range(1,10):
    p=json.loads((out/f"pair-{i:02d}.json").read_text())
    ss=p["snapshots"]
    for s in ss:
        g=np.asarray(s["gram"])
        assert np.allclose(g[:4].sum(0),g[4],atol=g[4,4]*1.e-9,rtol=1.e-7)
    for row in p["windows"]:
        # Change the prediction target to y-D and subtract D from each prediction.
        m=np.eye(5)
        m[-1,0]=-1
        g=m@np.asarray(row["gram"])@m.T
        for method,c in weights.items():
            delta=np.asarray(c)-np.eye(4)[0]
            rows.append(dict(i=i,kind=p["kind"],start=row["start"],model=method,
                             **distances(g,delta)))
            if method=="carry":
                assert rows[-1]["error"]==1
save("change",rows)
print("direct effects, additive closure and increment reference verified")
