import numpy as np
import torch
from ranking import Record, extract, predict, rank, separation

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(139)
trials = 0
for size in (20,119):
    for rep in range(6):
        cols = torch.randperm(size,device=dev)[:10].sort().values
        z = torch.randint(-2,3,(120,size),device=dev).float()
        for old in (True,False):
            ids = torch.arange(size,device=dev)
            allowed = cols if old else ids[~torch.isin(ids,cols)]
            y = allowed[torch.arange(len(z),device=dev)%len(allowed)]
            scores = Record(*(v.cpu().numpy() for v in extract(z,y,cols,old)))
            for shift in (-3.,-1.,-.125,0.,.75,2.):
                moved = z.double()
                moved[:,cols] += shift
                assert np.array_equal((moved.argmax(1)==y).cpu().numpy(),predict(scores,old,shift))
                trials += 1
a,b = scores.gap[:50],scores.gap[50:]
diff = a[:,None]-b[None,:]
assert abs(rank(a,b)-100*((diff>0).mean()+.5*(diff==0).mean()))<1.e-10
assert rank(a,b)==rank(a+2,b+2)
assert rank(a,a)==50.
rng = np.random.default_rng(811)
p,q = [Record(u,u==0,rng.random(len(u))>.3) for u in (a,b)]
v = separation(p,q,p,q)
assert abs(v["both"]-100*((diff>0)+.5*(diff==0))[p.eligible][:,q.eligible].sum()/diff.size)<1.e-10
print("verified",trials,"shifted argmax identities, ranks, ties and conditional decomposition",dev)
