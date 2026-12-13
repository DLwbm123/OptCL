"""Separate the input-independent part of the historical LoRA tangent projector."""
import torch


class Component:
    def __init__(self,full,rule):
        assert rule in ("joint","outer","inner","sham")
        assert not full.separate
        self.full=full
        self.rule=rule
        self.basis=torch.linalg.qr(full.b.double(),mode="reduced")[0].to(full.b)
        m,r=full.b.shape
        self.dimensions=(r*(m-r),r*full.u.shape[1])
        self.width=full.a.numel()+full.b.numel()

    def outer(self,v):
        X,Y=self.full.unpack(v)
        Z=Y-self.basis@(self.basis.T@Y)
        return torch.cat((torch.zeros_like(X).flatten(1),Z.flatten(1)),dim=1)

    def __call__(self,v):
        if self.rule=="outer":
            return self.outer(v)
        p=self.full(v)
        return p if self.rule=="joint" else p-self.outer(v)

    def energy(self,v):
        # Diagnostics use the same full product on the selected historical keys.
        return self.full.energy(v)


@torch.no_grad()
def measure(layers,actual,summed,last):
    branches={k:[] for k in ("T","R","P","PT","RT","TT","TP")}
    pack=torch.stack((actual,summed,last))
    for f,v in zip(layers,pack.split([l.width for l in layers],1)):
        p=f.full(v)
        t=f.outer(v)
        r=p-t
        branches["T"].append(t)
        branches["P"].append(p)
        branches["R"].append(r)
        branches["PT"].append(f.full(t)-t)
        branches["RT"].append(f.outer(r))
        branches["TT"].append(f.outer(t)-t)
        branches["TP"].append(f.outer(p)-t)
    def power(v):
        return v.square().sum(dim=1,dtype=torch.float64)
    u={name:power(torch.cat(values,1)) for name,values in branches.items()}
    total=power(pack).clamp_min(1.e-30)
    split=((u["P"]-u["T"]-u["R"]).abs()/total).amax()
    error=torch.stack([(u[k]/total).sqrt().amax() for k in ("PT","RT","TT","TP")]).amax()
    rows={"pieces":split,"composition":error}
    for i,name in enumerate(("actual","uncorrected","proposal")):
        rows[name]=total[i]
        for comp in ("T","R","P"):
            rows[name+"_"+comp]=u[comp][i]
    values=dict(zip(rows,torch.stack(list(rows.values())).tolist()))
    for j,k in enumerate(("dim_T","dim_R")):
        values[k]=sum(layer.dimensions[j] for layer in layers)
    return values
