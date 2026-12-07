import numpy as np
from solver import quadratic, diagonal, operator, sym, TOL

ADAM=('adam','hard','soft','metric','workspace')
ARMS=ADAM+('ray','curvature','scalar_rel','diag_h','diag_g','scalar_h','full',
           'pilot','pilot_exact','oracle','oracle_ray','oracle_step','polar','half','uncorrected','crossfit')
GAMMAS=(1e-4,1e-3,1e-2)


def stats(z):
    mean=z.mean(0)
    c=z-mean
    n=np.einsum('lai,laj->ij',c,c)/(len(z)*(len(z)-1))
    gram=mean.T@mean
    raw=sym(gram-n)
    vals,vec=np.linalg.eigh(raw)
    return mean,(vec*np.maximum(vals,0))@vec.T,n,vals


def adam(g,obs,state,workspace):
    q=obs['q']
    m,v=(obs['mq'],obs['vq']) if workspace else (obs['ma'],obs['va'])
    ga=g if workspace else g@q.T
    t=17 if state=='old' else 1
    if state!='old':
        m=v=0
    denom=np.sqrt((.999*v+.001*ga**2)/(1-.999**t))+1e-8
    direction=-(.9*m+.1*ga)/(1-.9**t)/denom
    return (direction if workspace else direction@q),denom


def ray(direction,g,h,k,e,b):
    numer=-np.sum(g*direction)
    den=np.sum((direction@h)*direction)
    a=max(0.,numer/max(den,1e-20))
    a=min(a,1/max(np.linalg.norm(direction),1e-20))
    lin=np.sum(e*direction)
    cur=max(0.,np.sum((direction@k)*direction))
    if .5*cur*a*a+lin*a>b:
        if cur<1e-18:
            a=b/max(lin,1e-18)
        else:
            a=max(0.,(-lin+np.sqrt(lin*lin+2*cur*b))/cur)
    return a*direction


def update(name,obs,b,state,config,truth=None):
    g=obs['z'].mean(0)
    h,k,e=obs['h'],obs['k'],obs['old']
    q=obs['q']
    eye=np.eye(4)
    solver_error=0.; lam=rho=0.; raw_norm=0.
    if name.startswith('oracle') or name=='pilot_exact':
        h,k,e=truth['h'],truth['k'],truth['old']
    try:
        if name in ADAM or name in ('ray','oracle_ray'):
            direction,den=adam(g,obs,state,name=='workspace')
            if name.endswith('ray'):
                raw=ray(direction,truth['mu'] if name=='oracle_ray' else g,h,k,e,b)
            else:
                raw=direction*config[0]
            raw_norm=np.linalg.norm(raw)
            if name=='adam':
                delta=raw/max(1.,raw_norm)
            else:
                target=0. if name=='hard' else b
                metric=q.T@(den[:,:,None]*q) if name=='metric' else eye
                # Projection of the original ambient Adam step in its own metric.
                if name=='metric':
                    m=obs['ma'] if state=='old' else 0
                    t=17 if state=='old' else 1
                    rhs=-config[0]*(.9*m+.1*(g@q.T))@q/(1-.9**t)
                else:
                    rhs=raw
                delta,_,solver_error=quadratic(rhs,metric,k,target,e if np.any(e) else None)
        elif name in ('curvature','oracle_step'):
            grad=truth['mu'] if name=='oracle_step' else g
            delta,(lam,rho),solver_error=quadratic(-grad,h,k,b,e if np.any(e) else None)
            raw_norm=np.linalg.norm(delta)
        else:
            base=obs['pilot'] if name in ('pilot','pilot_exact') else obs['z']
            def fit(z,execute,noise_scale=1.):
                nonlocal lam,rho,solver_error
                mean,s,n,_=stats(z)
                n=n*noise_scale
                if name=='oracle':
                    s,n=truth['s'],truth['n']
                if name=='uncorrected':
                    s=mean.T@mean
                if name=='half':
                    _,s,n,_=stats(z.reshape(2,4,48,4).mean(1))
                m=s+n
                m=m+config[0]*max(np.trace(m)/4,1e-12)*eye
                hh=h+config[1]*max(np.trace(h)/4,1e-12)*eye
                if name=='oracle':
                    m=s+n; hh=h
                if name=='scalar_h':
                    hh=eye*np.trace(hh)/4
                if name=='scalar_rel':
                    s=m*(np.trace(s)/np.trace(m))
                if name in ('diag_h','diag_g'):
                    gram=hh if name=='diag_h' else np.einsum('lai,laj->ij',z,z)
                    basis=np.linalg.eigh(sym(gram))[1]
                    p,(lam,rho),r=diagonal(s,m,hh,k,basis,b)
                else:
                    p,(lam,rho),r=operator(s,m,hh,k,b)
                solver_error=max(solver_error,r)
                return -execute@p
            if name=='polar':
                u,_,v=np.linalg.svd(g,full_matrices=False)
                raw=ray(-u@v,g,h,k,e,b)
            elif name=='crossfit':
                z=obs['z']
                raw=(fit(z[:4],z[4:].mean(0))+fit(z[4:],z[:4].mean(0)))/2
            else:
                raw=fit(base,g)
            raw_norm=np.linalg.norm(raw)
            delta,_,r=quadratic(raw,eye,k,b,e if np.any(e) else None)
            solver_error=max(solver_error,r)
        if not np.isfinite(delta).all():
            raise ArithmeticError('nonfinite update')
        return delta,(raw_norm,lam,rho,solver_error,0)
    except (ArithmeticError,np.linalg.LinAlgError,FloatingPointError):
        return np.zeros_like(g),(raw_norm,lam,rho,solver_error,1)


def evaluate(delta,truth):
    g,h,k,e=(truth[x] for x in ('mu','h','k','old'))
    gain=-np.sum(delta*g)-.5*np.sum((delta@h)*delta)
    risk=np.sum(delta*e)+.5*np.sum((delta@k)*delta)
    scale=.5*np.sum(np.linalg.solve(h,g.T).T*g)
    axes=truth['axes']
    modes=delta@axes
    return gain, gain/scale, risk, (modes*modes).sum(0)
