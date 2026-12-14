from pathlib import Path
import sys
import runpy
import torch
from signed import net_losses,teacher_score

root=Path(__file__).resolve().parent
parent=root.parent/"transfer_boundary_v159"
sys.path.insert(0,str(parent))
from boundary import borders,objective


def check(dev):
    torch.manual_seed(7932)
    z=torch.cartesian_prod(*[torch.arange(-1,2,device=dev)]*4).float()
    a=z.repeat_interleave(len(z),0)
    b=z.repeat(len(z),1)
    new=torch.tensor([0,2],device=dev)
    for label in (0,2):
        y=torch.full((len(a),),label,device=dev,dtype=torch.long)
        initial=borders(a,y,new)
        current,base=objective(b,y,new,initial)
        m=net_losses(initial,current,base)
        relative=(a.argmax(1)==y).double()-(b.argmax(1)==y).double()
        assert (relative<=m["net"]).all() and (m["net"]<=base["boundary"]).all()
        assert (m["credit"]<=((relative<0).double())).all()
        assert (m["tight"]<base["boundary"]).any() and (m["net"]<0).any()
    a=torch.tensor([[1.,2.,-1.,-2.],[4.,1.,2.,-1.]],device=dev)
    b=torch.tensor([[2.,1.5,-1.,-2.],[3.,1.,2.,-1.]],device=dev,requires_grad=True)
    y=torch.zeros(2,device=dev,dtype=torch.long)
    initial=borders(a,y,new)
    current,base=objective(b,y,new,initial)
    m=net_losses(initial,current,base)
    grad=torch.autograd.grad(m["net"].sum(),b)[0]
    assert (grad[:,0]<0).all()
    torch.testing.assert_close(m["net"],torch.tensor([-1/3,4/9],device=dev,dtype=torch.double))
    target=torch.softmax(torch.randn(20,2,device=dev),1)
    logits=torch.randn(20,4,device=dev)
    whole=teacher_score((new,target),logits,0)
    piece=torch.cat([teacher_score((new,target),logits[:7],0),teacher_score((new,target),logits[7:],7)])
    torch.testing.assert_close(whole,piece,atol=1.e-6,rtol=1.e-6)
    assert (teacher_score((new,target),logits+torch.tensor([0.,1.,0.,1.],device=dev),0)>whole).all()
    print("passed",dev,2*len(z)**2,"score pairs, signed derivatives and teacher columns",flush=True)


if __name__=="__main__":
    runpy.run_path(str(parent/"check.py"),run_name="__main__")
    check("cuda" if torch.cuda.is_available() else "cpu")
