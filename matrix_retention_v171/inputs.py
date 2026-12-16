"""Use only the five local training batches. Partition once, before either view."""
from pathlib import Path
import pickle

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def split(root,plan):
    images=[]
    labels=[]
    for i in range(1,6):
        with (root/f"data_batch_{i}").open("rb") as f:
            block=pickle.load(f,encoding="latin1")
        images.append(block["data"])
        labels.extend(block["labels"])
    x=np.concatenate(images).reshape(-1,3,32,32).transpose(0,2,3,1)
    y=np.array(labels)
    assert x.shape==(50000,32,32,3) and x.dtype==np.uint8
    gen=np.random.default_rng(plan["partition"])
    keep=np.zeros(len(y),dtype=bool)
    for j in range(10):
        ids=gen.permutation(np.flatnonzero(y==j))
        assert len(ids)==plan["train"]+plan["heldout"]==5000
        keep[ids[:plan["heldout"]]]=True

    class View(Dataset):
        def __init__(self,root,train,transform,download):
            ids=np.flatnonzero(~keep if train else keep)
            self.data=x[ids]
            self.targets=y[ids].tolist()
            self.classes=list(range(10))
            self.transform=transform
            self.fixed=None
            if not train:
                assert [type(t).__name__ for t in transform.transforms]==["ToTensor","Normalize"]
                z=torch.from_numpy(self.data).permute(0,3,1,2).contiguous().float().div_(255)
                self.fixed=transform.transforms[-1](z)
                assert torch.equal(self.fixed[0],transform(Image.fromarray(self.data[0])))

        def __len__(self):
            return len(self.targets)

        def __getitem__(self,i):
            image=self.transform(Image.fromarray(self.data[i])) if self.fixed is None else self.fixed[i]
            return image,self.targets[i]

    return View


class Batches:
    """The upstream loader uses the CPU RNG for its sampler and torchvision transforms."""
    def __init__(self,loader,seed):
        assert not loader.num_workers and len(loader)==71
        self.loader=loader
        self.generator=torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.generator.get_state())
            source=iter(self.loader)
            self.generator.set_state(torch.get_rng_state())
        for _ in range(len(self.loader)):
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.generator.get_state())
                value=next(source)
                self.generator.set_state(torch.get_rng_state())
            yield value


def describe(dataset,job):
    n=[len(d) for d in dataset._train_datasets]
    m=[len(d) for d in dataset._task_test_datasets]
    order=dataset._task_schedule
    assert order==[[2*t,2*t+1] for t in range(5)]
    assert n==[9000]*5 and m==[1000]*5 and len(dataset._test_dataset)==5000
    assert len(dataset._train_datasets[0].dataset)==45000
    original=dataset.set_level
    def loader(level,batch_size):
        return Batches(original(level,batch_size),67703+job[3]*101+level)
    dataset.set_level=loader
    return dict(train=n,tests=m,sequence=order)


@torch.no_grad()
def grid(dataset,model,stage):
    prev=model.training
    model.eval()
    rows=[]
    for j in range(stage+1):
        subset=dataset._task_test_datasets[j]
        ds=subset.dataset
        ids=torch.as_tensor(subset.indices,dtype=torch.long)
        x=ds.fixed[ids]
        y=torch.tensor(ds.targets,dtype=torch.long)[ids].cuda()
        assert len(y)==1000 and (y//2==j).all()
        output=torch.cat([model(part.cuda()) for part in x.split(256)])
        assert output.shape==(len(y),10) and torch.isfinite(output).all()
        pred=output.argmax(1)
        group=pred//2
        inside=output[:,2*j:2*j+2].argmax(1)==y%2
        hit=pred==y
        lost=inside&~hit
        assert (inside|~hit).all() and not (lost&(group==j)).any()
        buckets=[int((lost&(group==k)).sum()) for k in range(5)]
        a=int(hit.sum())
        b=int(inside.sum())
        assert sum(buckets)==b-a
        rows.append(dict(task=j+1,n=len(y),hits=a,within=b,cross=b-a,lost_to=buckets,
                         current=buckets[stage],old=sum(buckets[:stage]),future=sum(buckets[stage+1:])))
    model.train(prev)
    return rows
