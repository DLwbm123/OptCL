import json
from pathlib import Path
import torch
from signals import parts,combine


def check():
    cfg=json.loads(Path("lock.json").read_text())
    prev=json.loads((Path.cwd().parent/cfg["match"]/"lock.json").read_text())
    for k in ("steps","block","angles","pairs","settings","lanes","cap","allow_miss","delta_ce","reference"):
        assert cfg.get(k)==prev.get(k)
    assert set(cfg["goals"])==set(cfg["sources"])
    assert all(labels==prev["goals"]["bridge"] for labels in cfg["goals"].values())
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(971)
    for d,n in [(20,10),(101,15),(151936,15)]:
        old=torch.randperm(d,device=device)[:n]
        q=torch.softmax(torch.randn(5,n,dtype=torch.float64,device=device),1)
        z=torch.randn(5,d,dtype=torch.float64,device=device,requires_grad=True)
        full,inside,mass=parts(z,old,q)
        torch.testing.assert_close(full,inside+mass,atol=1.e-11,rtol=1.e-11)
        a,b,c=[torch.autograd.grad(x.sum(),z,retain_graph=True)[0] for x in (full,inside,mass)]
        torch.testing.assert_close(a,b+c,atol=1.e-10,rtol=1.e-10)
        assert float(b.index_select(1,old).sum(1).abs().max())<1.e-10
        assert float(c.index_select(1,old).sum(1).max())<0
        v={x:dict(conditional=b,mass=c,teacher=a,within=a,outside=a) for x in ("A","F")}
        for name,sel in cfg["sources"].items():
            actual=combine(v,sel)["teacher"]
            expected={"mass":c,"conditional":b}.get(name,a)
            torch.testing.assert_close(actual,expected)
    print("value and gradient identities verified")


if __name__=="__main__":
    check()
