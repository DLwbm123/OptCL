"""Score-free checks of the analytic case, nonorthogonal intervals and GPU writes."""
from pathlib import Path
import json
import math
import torch
from optimizer import Bank, Block, norm, dot, gram, solve, geometry, select

cfg = json.loads(Path("plan.json").read_text())["algorithm"]
a0 = cfg["ray_root"]
torch.manual_seed(20601)


def atom(l,v,z=0.,q=0.,radius=1.,born=0):
    return dict(L=l,V=v,B=radius,z=z,q=q,weight=1.,born=born)


def example():
    e = torch.eye(2,dtype=torch.double)[:,:1]
    g = torch.ones(2,2,2,dtype=torch.double)/2
    records = [[atom(e,e,.75,q)] for q in (9/64,9/32)]
    bank = Bank(g,records,.5)
    lo,hi = bank.interval()
    torch.testing.assert_close(hi.flatten(),torch.tensor([5/96,7/48],dtype=g.dtype))
    x,_,_ = solve(g,bank,lo*3,hi*3,1.,a0)
    rank = torch.linalg.matrix_rank(x,atol=1.e-9).tolist()
    assert rank==[2,1] and torch.allclose(x[1],a0*g[1])
    alone = Bank(g,records,1.)
    y = solve(g,alone,*[3*p for p in alone.interval()],1.,a0)[0]
    torch.testing.assert_close(y[0],y[1])
    return dict(path_ranks=rank,upper=hi.flatten().tolist(),absolute_rank=torch.linalg.matrix_rank(y).tolist())


def feasibility():
    def column(n):
        x = torch.randn(n,1,dtype=torch.double)
        return x/x.norm()
    g = torch.randn(96,5,9,dtype=torch.double)
    g /= norm(g)
    items = [atom(column(5),column(9),z=.073,q=.001,radius=.1) for _ in range(4)]
    records = [items]*len(g)
    assert select(items+[items[0]],4,.001)[-1] is items[-1]
    bank = Bank(g,records,.5)
    lo,hi = bank.interval()
    x,_,rank = solve(g,bank,lo,hi,1.,a0)
    y, v = bank.obs(x), bank.obs(g)
    tight = torch.maximum(lo-y,y-hi).max()
    assert tight<1.e-10 and norm(x).max()<=1+1.e-10 and (dot(g,x)>=0).all()
    a = (torch.where(v<0,-lo,hi)/v.abs().clamp_min(1.e-20)).amin(1,keepdim=True).clamp_max(a0)
    def objective(z):
        r = gram(z)
        return .5*dot(z,z)+.25*rank*dot(r,r)-dot(g,z)
    gain = objective(a*g)-objective(x)
    assert gain.min()>=-1.e-12
    return dict(samples=len(x),violation=max(0.,float(tight)),min_gain=float(gain.min()),
                min_gram_eigenvalue=float(torch.linalg.eigvalsh(geometry(items))[0]))


def device():
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = torch.Generator().manual_seed(cfg["basis_seed"])
    w = torch.randn(3,25,9,device="cuda")*.04
    grad = torch.randn_like(w)
    scale = w.new_ones(())
    prior = None
    errors, rejected, active, states = [],[],[],[]
    for stage in range(6):
        op = Block(w,"path",cfg,prior,stage)
        ctl = Block(w,"matched",cfg,None,stage)
        op.begin(grad,0,rng)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                w.copy_(op.update(w,grad,scale)[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                new,length,_,_ = op.update(w,grad,scale)
                ref,ctrl,_,_ = ctl.update(w,grad,scale,length[:,None,None] if stage else None)
            entry = w.clone()
            if op.bank:
                z0 = op.bank.z.clone()
            for j in range(32):
                if j==4:
                    scale.fill_(.4)
                grad.normal_()
                graph.replay()
                if stage==0:
                    torch.testing.assert_close(new,ref)
                errors.append((ctrl-length).abs().max()/op.scale)
                w.copy_(new)
            if op.bank:
                torch.testing.assert_close(op.bank.z-z0,op.bank.obs((w-entry).mT).double(),atol=1.e-7,rtol=1.e-4)
            scale.fill_(1.)
            prior,rep = op.finish(37)
            states.append(len(prior[0]))
            rejected.extend(p["rejected"] for p in rep)
            active.extend(p["clipped_ray"] for p in rep)
            zero = torch.zeros_like(w)
            torch.testing.assert_close(op.update(w,zero,scale)[0],w)
            del graph
        torch.cuda.current_stream().wait_stream(stream)
    err = torch.stack(errors).max().item()
    assert err<cfg["match_ceiling"] and max(active)>0 and max(rejected)<=cfg["reject_ceiling"]
    assert states==[1,2,3,4,4,4]
    return dict(peak_length_error=err,max_rejection=max(rejected),max_clipped=max(active),counts=states)


if __name__=="__main__":
    result = dict(analytic=example(),square_vs_ray=feasibility(),graph=device())
    print(result)
    Path("checks.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
