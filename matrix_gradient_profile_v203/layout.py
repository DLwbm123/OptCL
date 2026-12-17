"""Check the short-side input layout against the original first-task kernel on CUDA."""
import json
from pathlib import Path
import torch
from native import Metric,Rule,tr,inner


@torch.no_grad()
def check(m,n):
    w=torch.randn(1,m,n,device="cuda")*.05
    g=torch.randn_like(w)
    M=Metric(w.device,w.dtype)
    l=.02
    length=l/.1*.0002*(m*n)**.5
    def write(x):
        d=-l*(M(x)@x)
        d=d*(length/inner(d,d).sqrt().clamp_min(1.e-20))
        return w+(tr(d) if m>n else d)
    unstacked=g.unbind()
    baseline=write(torch.stack([z.T if m>n else z for z in unstacked]))
    x=tr(g) if m>n else g
    initial=write(x)
    corrected=write(x.contiguous())
    live,_=Rule(w,"origin",36).update(w,g,l,.1,.0002)
    assert torch.equal(corrected,baseline)
    return dict(shape=[m,n],strided=int((baseline!=initial).sum()),peak=float((baseline-initial).abs().max()),
                contiguous=int((baseline!=corrected).sum()),live=int((baseline!=live).sum()))


if __name__=="__main__":
    torch.manual_seed(217)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    rows=[check(m,n) for m,n in ((64,27),(128,64),(256,128),(512,256),(100,512))]
    print(rows)
    if all(v["live"]==0 for v in rows):
        Path("layout.json").write_text(json.dumps(rows,indent=2)+"\n")
