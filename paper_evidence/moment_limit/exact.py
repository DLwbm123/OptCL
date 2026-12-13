"""Two histories with indistinguishable second moments. Pure Python, exact arithmetic."""
from collections import Counter
from fractions import Fraction as F
from itertools import product

D=512
USED=47
NORM2=196**2+1


def panel(parity,endpoint):
    """(count, label, coordinates). Omitted columns through 512 are exactly zero."""
    if parity not in (-1,1) or endpoint not in ("A","B"):
        raise ValueError("unknown example")
    v,d={"A":(47,45),"B":(44,-46)}[endpoint]
    def bitpairs(x):
        return [z for sign in x for z in (49+sign,49-sign)]
    rows=[]
    for block in range(5):
        def add(count,label,core):
            assert count%2==0 and len(core)==9 and min(core)>=0
            assert sum(z*z for z in core)==196**2
            for bit in (0,1):
                x=[0]*USED
                x[9*block:9*(block+1)]=core
                x[45+bit]=1
                rows.append((count//2,2*block+label,tuple(x)))
        for s in product((-1,1),repeat=3):
            if s[0]*s[1]*s[2]==parity:
                add(112,0,[122]+bitpairs([39*t for t in s])+[0,0])
        add(2,0,[196]+[0]*8)
        add(450,1,[0]*8+[196])
        for t in (1,-1):
            add(450,10+int(t<0),[61+t*v]+bitpairs([t*d]*3)+[61-t*v,0])
    counts=Counter()
    for n,y,x in rows:
        counts[y]+=n
    assert counts==Counter({y:450 for y in range(20)})
    return rows


def nz(row):
    return [(i,z) for i,z in enumerate(row) if z]


def statistics(rows,classes):
    # Include the intercept as the last coordinate.
    gram=[[0]*(USED+1) for _ in range(USED+1)]
    rhs=[[0]*classes for _ in gram]
    for n,y,x in rows:
        active=nz(x+(1,))
        for i,a in active:
            rhs[i][y]+=n*a
            for j,b in active:
                gram[i][j]+=n*a*b
    return gram,rhs


def inverse(matrix):
    n=len(matrix)
    a=[[F(v) for v in row]+[F(i==j) for j in range(n)] for i,row in enumerate(matrix)]
    # Ridge with a free intercept is positive definite when trace and sample size are positive.
    for j in range(n):
        pivot=a[j][j]
        assert pivot>0
        a[j]=[v/pivot for v in a[j]]
        for i in range(n):
            factor=a[i][j]
            if i!=j and factor:
                a[i]=[x-factor*y for x,y in zip(a[i],a[j])]
    return [r[n:] for r in a]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b) if x and y)


def evaluate(rows,classes):
    gram,rhs=statistics(rows,classes)
    n=gram[-1][-1]
    sums=gram[-1][:-1]
    trace=sum(gram[i][i] for i in range(USED))-F(dot(sums,sums),n)
    rho=trace/D
    assert trace>0
    for j in range(USED):
        gram[j][j]+=rho
    inv=inverse(gram)
    columns=list(zip(*rhs))
    weights=[[dot(row,column) for column in columns] for row in inv]
    scores=[]
    old_loss=new_loo=0
    hits=[0,0]
    wins=[]
    for count,y,x in rows:
        vec=x+(1,)
        out=[dot(vec,col) for col in zip(*weights)]
        scores.append(out)
        margin=out[y]-max(z for j,z in enumerate(out) if j!=y)
        assert margin
        wins.append(abs(margin))
        if margin>0:
            hits[int(y>=10)]+=count
        error=sum((p-int(j==y))**2 for j,p in enumerate(out))
        if y<10:
            old_loss+=count*error
        else:
            support=nz(vec)
            h=sum(a*inv[i][j]*b for i,a in support for j,b in support)
            assert 0<=h<1
            new_loo+=count*error/(1-h)**2
    return dict(old=F(old_loss,4500),current=F(new_loo,4500),hits=hits,
                coeff=weights,scores=scores,rho=rho,margin=min(wins))


def history(rows):
    return [r for r in rows if r[1]<10]


def current(rows):
    return [r for r in rows if r[1]>=10]


def check(quiet=False):
    panels={(s,k):panel(s,k) for s in (1,-1) for k in ("A","B")}
    h1,h2=(history(panels[s,"A"]) for s in (1,-1))
    assert statistics(h1,10)==statistics(h2,10)
    for y in range(10):
        assert statistics([r for r in h1 if r[1]==y],10)==statistics([r for r in h2 if r[1]==y],10)
    for s in (1,-1):
        h=history(panels[s,"A"])
        assert h==history(panels[s,"B"])
        assert evaluate(h,10)["hits"]==[4500,0]
    # The global new mean is constant. Centering within each class leaves the same
    # nonzero variation on the two auxiliary coordinates, so the polar factor is I.
    u,v=[current(panels[1,k]) for k in ("A","B")]
    assert statistics(u,20)[0][-1]==statistics(v,20)[0][-1]
    assert all(r[0:2]==t[0:2] for r,t in zip(u,v))
    for j in range(0,len(u),2):
        a,b=[tuple(x-y for x,y in zip(w[j][2],w[j+1][2])) for w in (u,v)]
        assert a==b and dot(a,a)==2
    res={k:evaluate(rows,20) for k,rows in panels.items()}
    for k in ("A","B"):
        assert current(panels[1,k])==current(panels[-1,k])
        for field in ("coeff","old","current","rho"):
            assert res[1,k][field]==res[-1,k][field]
    for s in (1,-1):
        for key in ("old","current"):
            assert res[s,"B"][key]<res[s,"A"][key]
        assert res[s,"B"]["hits"][0]-res[s,"A"]["hits"][0]==s*560
    for (s,k),r in res.items():
        assert r["hits"][1]==4500 and r["margin"]>F(1,5)
        if not quiet:
            print(f'{s:+d} {k} old={float(r["old"]):.9f} current={float(r["current"]):.9f}'
                  f' correct={r["hits"]} smallest_abs_margin={float(r["margin"]):.6f}')
    return panels,res


if __name__=="__main__":
    check()
