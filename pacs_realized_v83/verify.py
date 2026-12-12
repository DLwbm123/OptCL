from pathlib import Path
import sys
root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root),str(root/"pacs_response_v50")]
from realized import np,torch,objective,point,search


def check():
    torch.manual_seed(206)
    torch.set_num_threads(1)
    rng=np.random.default_rng(914)
    errors=[]
    for i in range(32):
        x=torch.randn(64,17,dtype=torch.float64)
        x[:,-1]=1.
        h=torch.randn(20,17,dtype=torch.float64)
        h[:,-1]=1.
        v=torch.randn_like(x)
        v[:,-1]=0.
        w=torch.randn(17,7,dtype=torch.float64)
        target=(x+v)@w
        target-=target.mean(1,keepdim=True)
        f=h.T@h/len(h)
        def price(t):
            z=x+t*v+.5*t*(1.-t)*v.flip(0)
            value,old,b=objective(z,target,w,x,f)
            residual=target-z@w
            residual-=residual.mean(1,keepdim=True)
            penalty=(z-z.mean(0)).square().sum()/(z.size(1)-1)
            explicit=(residual-z@b).square().sum()+len(z)/len(h)*(h@b).square().sum()+penalty*b[:-1].square().sum()
            errors.append(abs(value-float(explicit)))
            return value,old
        mid=rng.uniform(.1,.9,3)
        a,log=search(mid,lambda t,a:price(t),price(0.),price(1.))
        assert log["loss"]<=min(log["base"],1.)
        assert min(a)>=0 and max(a)<=1
        assert np.allclose(a,point(log["parameter"],mid))
    assert search(np.ones(3),None,(0.,0.),(1.,1.))[1]["weak"]
    print("32 nonlinear probes; largest error against explicit historical design",max(errors))
    assert max(errors)<1.e-7


if __name__=="__main__":
    check()
