"""Forecasting from Gram matrices. Held out units are complete order-seed pairs."""
import numpy as np


def validate(g):
    assert np.isfinite(g).all() and np.allclose(g,g.T,rtol=1e-10,atol=1e-25)
    assert np.linalg.eigvalsh(g).min()>=-1.e-9*np.max(np.diag(g))


def ridge(train,idx,penalty):
    # Matrices use [D, C, M, V, y]. Each stream contributes equal mass.
    avg=np.mean([g/g[0,0] for g in train],axis=0)
    a=avg[np.ix_(idx,idx)]
    norm=np.sqrt(np.diag(a)).clip(min=1e-20)
    scaled=a/np.outer(norm,norm)
    rhs=avg[idx,-1]/norm
    w=np.linalg.solve(scaled+np.eye(len(idx))*penalty,rhs)/norm
    c=np.zeros(len(avg)-1)
    c[idx]=w
    return c


def distances(g,c):
    pred=float(c@g[:-1,:-1]@c)
    target=float(g[-1,-1])
    inner=float(c@g[:-1,-1])
    assert target>0
    rel=np.sqrt(max(0.,1.+(pred-2*inner)/target))
    cos=inner/np.sqrt(max(1e-60,pred*target))
    return dict(error=float(rel),cosine=float(cos),length=float(np.sqrt(max(pred,0.)/target)))


def predict(samples,penalty):
    rows=[]
    models=dict(carry=None,D=[0],DC=[0,1],DM=[0,2],DV=[0,3],DMV=[0,2,3],DCMV=[0,1,2,3])
    for unit,cur in samples:
        train=[g for tag,g in samples if tag["order"]!=unit["order"] and tag["lag"]==unit["lag"]]
        assert len(train)==6
        for model,cols in models.items():
            c=np.array([1.,0,0,0]) if cols is None else ridge(train,cols,penalty)
            rows.append(dict(**unit,model=model,**distances(cur,c),
                             **{"weight_"+k:float(x) for k,x in zip("DCMV",c)}))
    return rows


def effects(g):
    # Endpoint vectors in fixed order W, m, v, Wm, Wv, mv, Wmv relative to 000.
    p,m,v,pm,pv,mv,full=np.eye(7)
    assert g[-1,-1]>0
    def norm(x):
        return np.sqrt(max(0.,x@g@x/g[-1,-1]))
    def dot(x):
        return float(x@g@full/g[-1,-1])
    def shapley(a,b,c,ab,ac,bc):
        return a/3+(ab-b+ac-c)/6+(full-bc)/3
    lineage=[shapley(p,m,v,pm,pv,mv),shapley(m,p,v,pm,mv,pv),shapley(v,p,m,pv,mv,pm)]
    assert np.allclose(np.sum(lineage,0),full)
    return dict(retain_moments=norm(full-p),remove_first=norm(full-pv),remove_second=norm(full-pm),
                state_only=norm(mv),weight_only=norm(p),first_only=norm(m),second_only=norm(v),
                nonlinear=norm(full-p-m-v),w_m=norm(pm-p-m),w_v=norm(pv-p-v),m_v=norm(mv-m-v),
                triple=norm(full-pm-pv-mv+p+m+v),
                **{"projection_"+k:dot(x) for k,x in zip("Wmv",lineage)})
