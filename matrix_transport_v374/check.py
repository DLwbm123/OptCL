"""Independent algebra checks, endpoints and recovery on GPU."""
from pathlib import Path
import json,copy,sys,math
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_transport_v374.optimizer import TransportAdam,combine,contraction,signature,update
from matrix_shift_v367.observer import Change
from matrix_probe_v364.optimizer import gram_error
assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18453)


@torch.no_grad()
def check():
    kw=dict(device="cuda",dtype=torch.double)
    def orth(n,rank):
        a=torch.randn(128,n,1,**kw)
        a=a/a.norm(dim=(1,2),keepdim=True)
        return (torch.eye(n,**kw)-2*a@a.mT)[:,:,:rank]
    q=orth(19,5)
    t=torch.randn(128,7,5,**kw)
    u=torch.randn(128,7,19,**kw)
    v=torch.randn(128,19,4,**kw)/4
    e=torch.rand(128,5,**kw)+.3
    h=.05*torch.rand(128,5,**kw)
    y=orth(5,5)
    c=(y*torch.rand(128,1,5,**kw))@y.mT
    a,b,l,g=combine(q,t,e,c,v,u@v)
    a,b,l,g=[x.double()for x in (a,b,l,g)]
    r=e.sqrt()[:,None]
    s=(q*r)@c@(q*r).mT
    gram=(q*e[:,None])@q.mT+v@v.mT
    cross=(t*e[:,None])@q.mT+(u@v)@v.mT
    errors=[((a.mT@s@a)-l.sqrt()[:,:,None]*g*l.sqrt()[:,None]).abs().max(),
            (gram@a-a*l[:,None]).abs().max(),(cross@a-b*l[:,None]).abs().max()]
    H=contraction(g,h,"transport")
    J=contraction(g,h,"uniform")
    errors.append(((J-H).diagonal(dim1=-2,dim2=-1).sum(-1)).abs().max())
    I=torch.eye(5,**kw)
    large=torch.eye(19,**kw)
    penalty=torch.linalg.solve(I-H,H)
    exact=torch.linalg.solve(large+q@penalty@q.mT,(u+t@penalty@q.mT).mT).mT
    errors.append((u-(u@q-t)@H@q.mT-exact).abs().max())
    spectrum=torch.linalg.eigvalsh(g)
    assert spectrum.min()>-1.e-6 and spectrum.max()<1.000001
    err=torch.stack(errors).max().item()
    assert err<3e-6
    probe={}
    compare=[Change(),Change()]
    deviations=[]
    angles=[]
    for j in range(1,106):
        r=torch.randn(4,11,31,device="cuda")
        m=torch.randn_like(r)
        z=signature(list(r.unbind()),list(m.unbind()),r.new_full((4,),.5*math.log(341)))
        angles.append((z[1]-(r*m).sum((1,2))/(r.norm(dim=(1,2))*m.norm(dim=(1,2)))).abs().max())
        point=update(probe,j,z)
        val=[f.consume(j,x)for f,x in zip(compare,z)]
        if point is not None:
            deviations.append((point-torch.minimum(*val)).abs())
    angle=torch.stack(angles).max().item()
    innovation=torch.stack(deviations).max().item()
    assert angle<2e-5 and innovation<.001
    start=[torch.randn(*shape,device="cuda")*.06 for shape in ((7,15),(4,3,3,3),(7,15),(11,))]
    def group(seq=start):
        return [torch.nn.Parameter(x.clone())for x in seq]
    ps=group()
    plain=group()
    control=group()
    a=TransportAdam(ps,diagnostics=True)
    ref=torch.optim.Adam(plain,lr=5e-5)
    idle=TransportAdam(control)
    const=[torch.randn_like(x)for x in start]
    for i in range(120):
        for j,t in enumerate(ps):
            t.grad=const[j]+torch.randn_like(t)*.02
            if i>=50:
                t.grad=t.grad*(-500 if j==0 else -.02)
            plain[j].grad=control[j].grad=const[j]
            if i>=57:
                other[j].grad=t.grad
        a.step()
        ref.step()
        idle.step()
        if i==56:
            other=group(ps)
            resume=TransportAdam(other)
            resume.load_state_dict(copy.deepcopy(a.state_dict()))
        elif i>=57:
            resume.step()
    def diff(x,y):
        return torch.stack([(r-s).abs().max()for r,s in zip(x,y)]).max().item()
    event=a.report()
    assert event["change_sq"]>0 and event["events"]>0 and event["strength"]>.1
    assert gram_error(a)<1e-3 and gram_error(idle)<1e-3
    assert diff(ps,other)==diff(plain,control)==0.
    return dict(error=err,angle=angle,innovation=innovation,identity=diff(plain,control),
                resume=diff(ps,other),events=event["events"],signal=event["max_signal"],
                exposure=event["strength"],steps=120)


data=check()
print(data,flush=True)
(here/"results/math.json").write_text(json.dumps(data,allow_nan=False)+"\n")
