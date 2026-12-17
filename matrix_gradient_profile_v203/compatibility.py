"""No-data-access integration checks. Synthetic inputs, no performance claims."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from native import MatrixOptimizer,Rule


def encoder():
    block=nn.TransformerEncoderLayer(16,4,dim_feedforward=32,dropout=0.,batch_first=True)
    return nn.TransformerEncoder(block,2,enable_nested_tensor=False)


class Patches(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv2d(3,16,4,4)
        self.position=nn.Parameter(torch.randn(1,16,16)*.01)
        self.layers=encoder()
        self.head=nn.Linear(16,5)

    def forward(self,x):
        a=self.stem(x).flatten(2).transpose(1,2)+self.position
        return self.head(self.layers(a).mean(1))


class NextToken(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens=nn.Embedding(64,16)
        self.position=nn.Embedding(20,16)
        self.layers=encoder()

    def forward(self,x):
        idx=torch.arange(x.size(1))
        h=self.tokens(x)+self.position(idx)[None]
        h=self.layers(h,mask=idx[None,:]>idx[:,None],is_causal=True)
        return F.linear(h,self.tokens.weight)


class LowRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Linear(16,8).requires_grad_(False)
        self.a=nn.Linear(16,4,bias=False)
        self.b=nn.Linear(4,8,bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self,x):
        return self.base(x)+self.b(self.a(x))


def build(task):
    if task=="regression":
        return nn.Sequential(nn.Linear(12,24),nn.GELU(),nn.Linear(24,2))
    if task=="segmentation":
        return nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.ReLU(),
                             nn.Conv2d(8,8,3,padding=1),nn.ReLU(),nn.Conv2d(8,4,1))
    return {"patch_classification":Patches,"causal_lm":NextToken,"low_rank":LowRank}[task]()


def batch(task,phase):
    if task=="regression":
        x=torch.randn(8,12)
        return x,x[:,2*phase:2*phase+2]
    if task=="segmentation":
        x=torch.randn(4,3,16,16)
        return x,((x[:,0]>0).long()+2*(x[:,phase+1]>0).long())
    if task=="patch_classification":
        x=torch.randn(8,3,16,16)
        return x,x[:,phase,:5,:].mean(-1).argmax(1)
    if task=="causal_lm":
        x=(torch.randint(32,(4,17))+32*phase)
        return x[:,:-1],x[:,1:]
    assert task=="low_rank"
    x=torch.randn(8,16)
    return x,x[:,8*phase:8*phase+8].argmax(1)


def exercise(task,mode):
    torch.manual_seed(1901)
    model=build(task)
    fixed=[(p,p.detach().clone()) for p in model.parameters() if not p.requires_grad]
    ps=[p for p in model.parameters() if p.requires_grad]
    matrices=[p for p in ps if p.ndim>1]
    opt=MatrixOptimizer(ps,mode,batches=4)
    changed=0
    max_delta=0.
    for stage in range(2):
        for _ in range(4):
            x,y=batch(task,stage)
            opt.zero_grad()
            z=model(x)
            if task=="regression":
                loss=F.mse_loss(z,y)
            elif task=="causal_lm":
                loss=F.cross_entropy(z.flatten(0,1),y.flatten())
            else:
                loss=F.cross_entropy(z,y)
            loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in ps)
            with torch.no_grad():
                if stage:
                    # At identical (W, G), compare with the no-history matrix ray.
                    baseline=[]
                    for p in matrices:
                        w=p.reshape(1,p.size(0),-1)
                        ref=Rule(w,mode,4)
                        b,_=ref.update(w,p.grad.reshape_as(w),.1,.1,.0002)
                        baseline.append(b)
                opt.step()
                assert all(torch.isfinite(p).all() for p in ps)
                if stage:
                    for p,b in zip(matrices,baseline,strict=True):
                        assert opt.blocks[p].prior is not None
                        delta=float((b-p.reshape_as(b)).abs().max())
                        max_delta=max(delta,max_delta)
                        changed+=int(delta>1.e-7)
        opt.finish_task()
        assert all(opt.state[p]["profile"].numel()==p[0].numel() for p in matrices)
        assert all(torch.equal(p,q) for p,q in fixed)
    assert changed>0 and opt.stage==2
    return dict(model_task=task,mode=mode,stages=2,steps=8,matrices=len(matrices),
                profile_bytes=sum(opt.state[p]["profile"].nbytes for p in matrices),
                max_abs_difference=max_delta,distinct_matrix_steps=changed,
                observed_matrix_steps=len(matrices)*4,frozen_tensors=len(fixed))


if __name__=="__main__":
    rows=[exercise(task,mode) for task in ("regression","segmentation","patch_classification",
                                         "causal_lm","low_rank") for mode in ("origin","drift")]
    Path("compatibility.json").write_text(json.dumps(rows,indent=2)+"\n")
    print([(r["model_task"],r["mode"],r["matrices"],r["distinct_matrix_steps"]) for r in rows])
