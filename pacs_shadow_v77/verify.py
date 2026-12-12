import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from allocation import np,solve
from scipy.optimize import minimize


def test():
    rng = np.random.default_rng(232)
    errors=[]
    for i in range(60):
        x,y = rng.normal(size=(4,8)),rng.normal(size=(3,10))
        if i%6==0:
            x[0,:]=0
        if i%6==1:
            y[:]=0
        if i%6==2:
            x[2]=x[3]
            y[1]=y[2]
        if i%6==3:
            x[0]=-x[1]
        k,h = x@x.T,y@y.T
        for scalar in (True,False):
            n = 1 if scalar else 3
            def cons(v):
                a = np.broadcast_to(v[:n],(3,))
                r = np.r_[1.,-a]
                return [v[-1]-r@k@r,v[-1]-a@h@a]
            ref = minimize(lambda v:v[-1],[.5]*n+[20.],method="SLSQP",
                           bounds=[(0.,1.)]*n+[(0.,None)],constraints=dict(type="ineq",fun=cons),
                           options=dict(ftol=1.e-11,maxiter=500))
            assert min(cons(ref.x))>-1.e-6
            a,r = solve(k,h,scalar)
            errors.append(abs(r["loss"]-ref.fun))
    print(len(errors),"scalar and vector epigraphs. Worst absolute error",max(errors))
    assert max(errors)<1.e-6


if __name__=="__main__":
    test()
