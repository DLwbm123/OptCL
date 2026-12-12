import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from budget import select,np
from scipy.optimize import minimize


def check():
    rng=np.random.default_rng(2107)
    errors=[]
    for i in range(80):
        x,y=rng.normal(size=(4,12)),rng.normal(size=(3,7))
        if i%4==0:
            x[0]=x[1:].sum(0)
        if i%4==1:
            x[3]=x[2]
            y[2]=y[1]
        if i%4==2:
            x[0]=0.
        if i%4==3:
            x[0]=x[1]*500.
        k,h=x@x.T,y@y.T+x[1:]@x[1:].T
        a,r=select(k,h,"relative")
        if r["degenerate"]:
            assert np.all(a==0.)
            continue
        s,u=select(k*1.e-4,h*1.e4,"relative")
        assert abs(u["loss"]-r["loss"])<1.e-7
        assert .5-1.e-10<=r["fraction"]<=(np.sqrt(5)-1.)/2+1.e-10
        def feasible(v):
            z=v[:3]
            f=1.+z@(k[1:,1:]@z-2*k[1:,0])/r["capacity"]
            return [v[-1]-f,v[-1]-z@h@z/r["burden"]]
        init=list(np.array(r["ideal"])*r["fraction"])+[r["ray_value"]]
        ref=minimize(lambda v:v[3],init,bounds=[(0,1)]*3+[(0,None)],
                     constraints=dict(type="ineq",fun=feasible),method="SLSQP",
                     options=dict(ftol=1.e-11,maxiter=500))
        assert min(feasible(ref.x))>-1.e-6
        errors.append(abs(ref.fun-r["loss"]))
    print("80 designs including null responses, worst objective gap",max(errors))
    assert max(errors)<1.e-6


if __name__=="__main__":
    check()
