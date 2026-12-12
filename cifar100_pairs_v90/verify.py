from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from pairwise import build,predict,NAMES
from response_optimizer.readout import JointReadout

torch.set_num_threads(1)
torch.manual_seed(9090)
for d in (11,32,64):
    for g in (2,4,10):
        k=10*g
        y=torch.arange(k).repeat_interleave(13)
        x=torch.randn(len(y),d,dtype=torch.double)+torch.randn(k,d,dtype=torch.double)[y]
        h=JointReadout(d,k,"cpu")
        h.observe(x,y,k)
        xs=h.features(x)
        mu=xs.reshape(k,13,d).mean(1)
        residual=xs-mu[y]
        cov=residual.T@residual/len(y)
        cov.diagonal().add_(cov.trace()/d)
        p,log=build(h)
        z=predict(x,h,p)
        assert set(z)==set(NAMES)
        v=mu-mu.mean(0)
        ideal=torch.linalg.solve(cov,v.T).T*log["scale"]
        torch.testing.assert_close(p["linear"][0],ideal)
        i,j=torch.triu_indices(k,k,offset=1)
        keep=i//10!=j//10
        i,j=i[keep],j[keep]
        w0=h.coef.T
        w=w0[i]-w0[j]
        delta=((mu[i]-mu[j])*w).sum(1).clamp_min(0.)
        scale=1./(1.+delta.square()/(2.*(w*(w@cov)).sum(1)))
        rows=torch.eye(g,dtype=torch.double)
        m=rows[i//10]-rows[j//10]
        old=w0[::10]
        # Independent edge-wise least squares with an explicit gauge row.
        def fit(t):
            A=torch.vstack([scale.sqrt()[:,None]*m,torch.ones(1,g)])
            b=torch.vstack([scale.sqrt()[:,None]*t,torch.zeros(1,t.size(1))])
            return torch.linalg.lstsq(A,b).solution
        corr=fit(ideal[i]-ideal[j]-w)
        torch.testing.assert_close(p["graph"][0][::10]-old,corr,atol=1.e-8,rtol=1.e-8)
        w=p["graph"][0]
        t=-.5*((mu[i]+mu[j])*(w[i]-w[j])).sum(1)-h.intercept[i]+h.intercept[j]
        corr=fit(t[:,None])
        torch.testing.assert_close(p["graph"][1][::10]-h.intercept[::10],corr[:,0],atol=1.e-8,rtol=1.e-8)
print("9 graph systems, including 100 classes, equal direct edge-wise least squares")
