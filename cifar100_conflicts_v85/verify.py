from audit import audit,match,np
from itertools import permutations


rng=np.random.default_rng(19)
for l in range(1,7):
    for m in range(l,7):
        for _ in range(5):
            a,b=rng.integers(-7,8,l),rng.integers(-7,8,m)
            opt=max(sum(x+y>0 for x,y in zip(a,c)) for c in permutations(b,l))
            assert len(match(a,b))==len(match(b,a))==opt
for n in (40,150):
    for _ in range(30):
        z=rng.normal(size=(n,40))
        y=np.arange(n)%40
        z[np.arange(n),y]+=1.85
        a=audit(z,y)
        for _ in range(40):
            b=rng.normal(size=4)
            v=z+np.repeat(b,10)[None]
            assert (v.argmax(1)==y).sum()<=a["upper"]
            u=rng.normal(size=(n,4))
            v=v+np.repeat(u,10,axis=1)
            if (v.argmax(1)==y).sum()>=a["correct"]+(a["gap"]+1)//2:
                assert a["norm_lower"]<=np.linalg.norm(u-u.mean(1,keepdims=True))+1.e-10
z=np.zeros((4,20))
z[:2,10]=np.array([3,1])
z[2:,0]=np.array([3,1])
a=audit(z,np.array([0,0,10,10]))
assert a["obstruction"]==2 and a["upper"]==2 and a["norm_lower"]==0.
z=np.zeros((2,20))
z[:,10]=[1.,.2]
y=np.array([0,10])
a=audit(z,y)
assert a["obstruction"]==1 and a["gap"]==1 and abs(a["norm_lower"]-.4)<1.e-9
v=np.array([[.201,-.201],[-.201,.201]])
assert ((z+np.repeat(v+np.array([.3,-.3]),10,axis=1)).argmax(1)==y).sum()==2
assert np.linalg.norm(v)>=a["norm_lower"]
print("105 brute-force pair checks and 2400 independent perturbation checks passed")
