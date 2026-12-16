"""Fixed seven-way domain stream and growing single-head class stream."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from backend import cfg,base,matrix_groups,auxiliaries,flat,basis,state,epoch
from history import left_stack,exit_statistics
from stepper import Bank
import coherence


def layout(net,fixed):
    groups=matrix_groups(net)
    vectors=[p for name,p in net.named_parameters() if p.ndim==1 and not name.startswith("fc.")]
    vectors+=auxiliaries(net)
    fresh=[]
    bias=[]
    if fixed:
        groups.append([net.fc.weight])
        vectors.append(net.fc.bias)
    else:
        fresh=[(net.fc.weight,10)]
        bias=[(net.fc.bias,10)]
    all_params=sum(groups,[])+vectors+[p for p,n in fresh+bias]
    assert set(all_params)==set(net.parameters()) and len(all_params)==len(set(all_params))
    assert all(flat(p).untyped_storage().data_ptr()==p.untyped_storage().data_ptr() for p in sum(groups,[]))
    return groups,fresh,vectors,bias


class Domains:
    def __init__(self,split,order):
        assert split in ("cal","decision")
        self.names=cfg["fixed"]["orders"][order]
        self.split=split
        with Path("data/partition.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==9991
        self.pixels=np.load("data/domains.npy",mmap_mode="r")
        assert self.pixels.shape==(9991,224,224,3) and self.pixels.dtype==np.uint8
        self.ids={}
        claimed=set()
        for name in self.names:
            for part in ("train",split):
                selected=[(int(t["row_id"]),int(t["label"])) for t in rows if t["domain"]==name and t["partition"]==part]
                ids,labels=zip(*selected)
                assert set(labels)==set(range(7)) and not claimed.intersection(ids)
                assert len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<len(rows)
                claimed.update(ids)
                self.ids[name,part]=(list(ids),list(labels))
        self.mean=torch.tensor([.485,.456,.406],device="cuda").view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],device="cuda").view(1,3,1,1)
        self.tests=[]

    def load(self,name,part):
        ids,y=self.ids[name,part]
        blocks=[]
        for off in range(0,len(ids),128):
            x=torch.from_numpy(self.pixels[ids[off:off+128]]).cuda().permute(0,3,1,2)
            z=F.interpolate(x.float()/255,(96,96),mode="bilinear",align_corners=False)
            blocks.append(((z-self.mean)/self.std).contiguous())
        return torch.cat(blocks),torch.tensor(y,device="cuda")

    def enter(self,stage):
        self.current=self.load(self.names[stage],"train")
        self.steps=(len(self.current[1])+127)//128

    def batches(self,pair,seed=None):
        images,labels=pair
        if seed is not None:
            gen=torch.Generator(device="cuda").manual_seed(seed)
            ids=torch.randperm(len(labels),generator=gen,device="cuda")
        else:
            ids=torch.arange(len(labels),device="cuda")
        for idx in ids.split(128):
            x=images[idx]
            if seed is not None:
                flip=torch.rand(len(idx),device="cuda",generator=gen)<.5
                x=torch.where(flip[:,None,None,None],x.flip((-1,)),x)
            yield x,labels[idx]

    def epoch(self,net,opt,stage,seed,ep):
        net.train()
        for layer in net.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):
                layer.eval()
        count=0
        for x,y in self.batches(self.current,seed*10000+stage*100+ep):
            opt.zero_grad()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=net(x)
                assert logits.shape==(len(y),7)
                loss=F.cross_entropy(logits,y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            count+=1
        assert count==self.steps

    @torch.no_grad()
    def evaluate(self,net,stage):
        net.eval()
        self.tests.append(self.load(self.names[stage],self.split))
        hits=[]
        for pair in self.tests:
            counts=[]
            for x,y in self.batches(pair):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=net(x)
                assert torch.isfinite(z).all()
                counts.append((z.argmax(1)==y).sum())
            hits.append(int(torch.stack(counts).sum()))
        return dict(hits=hits,total=[len(y) for x,y in self.tests])


def measure_fixed(net,seq,stage,seed,groups,spaces):
    net.eval()
    ps=sum(groups,[])
    us=[u for block in spaces for u in block.unbind()]
    sums=[[torch.zeros_like(u) for u in us] for _ in range(2)]
    batches=seq.batches(seq.current,seed*10000+stage*100+97)
    count=0
    for j in range(cfg["probe_batches"]):
        x,y=next(batches)
        for xx,yy in zip(x.split(cfg["microbatch"]),y.split(cfg["microbatch"])):
            grad=torch.autograd.grad(F.cross_entropy(net(xx),yy),ps)
            for v,u,gg in zip(sums[j%2],us,grad):
                g=flat(gg)
                v.add_(g@(g.T@u))
            count+=1
    assert count==96
    values=[]
    start=0
    for u,group in zip(spaces,groups):
        end=start+len(group)
        a,b=[torch.stack(acc[start:end]) for acc in sums]
        zero=u.new_zeros((len(group),u.size(-1),flat(group[0]).size(1)))
        values.append(state(u,(a+b)/count,zero))
        start=end
    return values


def leave(net,seq,stage,seed,opt,fixed):
    net.zero_grad(set_to_none=True)
    us=[basis(z) for z in opt.ls]
    right=[basis(z) for z in opt.rs]
    if not stage:
        previous=None
        drift=[torch.zeros_like(u) for u in us]
    else:
        previous=opt.history
        right=[torch.cat((a,b),-1) for a,b in zip(opt.prior.right,right)]
        drift=[torch.cat((z*opt.scale,torch.zeros_like(u)),-1)
               for z,u in zip(opt.debt,us)]
    left=measure_fixed(net,seq,stage,seed,opt.groups,us) if fixed else exit_statistics(net,seq,stage,seed,us)
    bank=Bank(stage,left_stack(previous,left),right,drift)
    if opt.temporal:
        coherence.attach(bank,opt.prior)
    return bank


@torch.no_grad()
def predict(net,seq,stage):
    _,z,y=seq.evaluate(net,stage)
    assert z.shape==((stage+1)*500,(stage+1)*10) and torch.isfinite(z).all()
    pred=z.argmax(1)
    local=z.reshape(-1,stage+1,10)[torch.arange(len(y),device=y.device),y//10].argmax(1)
    matrix=torch.bincount(y//10*(stage+1)+pred//10,minlength=(stage+1)**2).view(stage+1,stage+1)
    a,b=[mask.view(stage+1,500).sum(1).tolist() for mask in [pred==y,local==y%10]]
    assert all(0<=i<=j<=500 for i,j in zip(a,b))
    return dict(hits=a,total=[500]*len(a),within=b,groups=matrix.tolist())
