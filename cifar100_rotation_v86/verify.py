from rotate import np,rotation,contrast_frame,extension

rng=np.random.default_rng(227)
err=0.
for i in range(100):
    d=32
    a,b=rng.normal(size=(2,10,d))
    if i==0:
        b=a
    u,v=contrast_frame(a),contrast_frame(b)
    def full(mode):
        l,r,c=rotation(a,b,mode)
        return np.eye(d)+l@(r-np.eye(len(r)))@l.T,c
    m,c=full("midpoint")
    q,_=full("direct")
    assert not c["fallback"]
    x=rng.normal(size=(d,45))
    x/=np.linalg.norm(x,axis=0)
    y=m@x
    err=max(err,np.linalg.norm(y.T@y-x.T@x),
            np.linalg.norm(q@u-v),np.linalg.norm(y.T@x-(q@x).T@y),
            np.linalg.norm(m@m-q),abs(np.linalg.norm(m-np.eye(d),2)-np.linalg.norm(m-q,2)))
    assert ((y*x).sum(0)>=c["cosine_bound"]-1.e-8).all()
    # A common reordering of labels only changes the contrast basis.
    p=rng.permutation(10)
    l,r,_=rotation(a[p],b[p],"midpoint")
    err=max(err,np.linalg.norm(m-(np.eye(d)+l@(r-np.eye(len(r)))@l.T)))
    f=extension(u,v)
    assert np.linalg.norm(q-f)<1.e-8
    assert rotation(a,-a,"midpoint")[2]["fallback"]
    assert rotation(a,np.zeros_like(b),"midpoint")[2]["fallback"]
print("100 random and boundary problems",err)
assert err<1.e-7
