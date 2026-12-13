"""Synthetic checks for known changes and the moment-preserving transformation."""
import math
import torch
from switches import compare,class_mean,reflect
from analyze import names
import run


def check(n,d,kind):
    # Labels deliberately interleaved before shuffling. Changes are generated before evaluation.
    y=torch.arange(n).repeat(7)
    y=y[torch.randperm(len(y))]
    start=torch.randn(len(y),d,dtype=torch.float64)
    terminal=start+torch.randn_like(start)*.19
    w=torch.randn(d+1,n+10,dtype=start.dtype)
    a=dict(w=w,x=start,shift=torch.zeros_like(w[:-1,0]))
    b=dict(w=w+.1*torch.randn_like(w),x=terminal,shift=torch.randn_like(w[:-1,0])*.1)
    if kind=="same":
        b=a
    if kind=="shift":
        b["x"]=start+b["shift"]
    if kind=="class":
        b["x"]=start+class_mean(terminal-start,y,n)
    result=compare(start,y,a,b)
    assert set(result["rows"])==set(names) and max(result["moments"].values())<1.e-12
    def independent(item):
        scores=item["x"]@item["w"][:-1]+item["w"][-1]
        return (scores.argmax(1)==y).long()
    z=independent(b)-independent(a)
    q=result["rows"]["actual"]
    assert int((z>0).sum())==q["won"]==q["common_win"]
    assert int((z<0).sum())==q["lost"]==q["common_loss"]
    for field in ("actual","shifted"):
        for key in ("a_loss","b_loss"):
            assert math.isclose(result["rows"][field][key],result["rows"][field+"_reflection"][key],rel_tol=1.e-12)
    cases={"shift":("shifted","from_A","true_by_class","true_average"),
           "same":("entry","shifted","from_A","true_by_class","fixed_A","true_average"),
           "class":("true_by_class",)}
    for name in cases.get(kind,()):
        r=result["rows"][name]
        for key in ("won","lost","initial","terminal","common_win","common_loss","reversed"):
            assert r[key]==q[key]
    x0,x1,err=reflect(start,terminal,y,n)
    y0,y1,err=reflect(x0,x1,y,n)
    assert torch.allclose(y0,start) and torch.allclose(y1,terminal) and err<1.e-12
    for j in range(n):
        assert torch.allclose(x0[y==j].mean(0),start[y==j].mean(0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(1785)
    for k in range(1,10):
        for mode in ("free","shift","class","same"):
            check(10*k,5+k,mode)
    print("36 pairs checked against direct decisions and classwise moment identities")
