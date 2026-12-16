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
        start=plan["offset"]
        assert start==plan["heldout"]==500
        chosen=ids[start:start+plan["heldout"]]
        assert not np.intersect1d(ids[:start],chosen).size
        keep[chosen]=True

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
