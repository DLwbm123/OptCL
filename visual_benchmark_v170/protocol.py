"""Pinned author entry points. All experiment labels are held in files or memory."""
import os
import sys
import json
import random
import importlib.util
import importlib
import contextlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torchvision
from PIL import Image

root=Path(__file__).resolve().parent
repos=["domain_il_pacs","class_il_cifar10","task_il_cifar100","task_il_cifar100"]
styles=[
    "",
    "--er-enable true --er-buffer-size 100 --er-replay-batch-size 32 --er-alpha 1.0",
    "--ewc-enable true --ewc-lambda 5000 --ewc-mode online --ewc-n-samples 1024",
    "--der-plus-plus-enable true --der-plus-plus-buffer-size 100 --der-plus-plus-replay-batch-size 32 --der-plus-plus-alpha 0.1 --der-plus-plus-beta 0.5",
]
schedules=[["photo","art_painting","cartoon","sketch"],
           ["art_painting","cartoon","sketch","photo"],
           ["sketch","photo","cartoon","art_painting"]]


def settings(b,reg,order,seed):
    if b==0:
        return (f"--benchmark domain_incremental --task PACS --model RESNET18_PACS --pretrained true "
                f"--pacs-root data/PACS --lr 5e-5 --n-epochs 15 --batch-size 32 {styles[reg]} "
                f"--order-idx {order} --seed {seed} --optimizer fogo --disable-wandb true").split()
    if b==1:
        assert reg==3
        return f"--seed {seed} --optimizer fogo --task-order main --disable-wandb".split()
    if b==3:
        assert reg==3
        return (f"--seed {seed} --benchmark class_incremental --task CIFAR100 --model RESNET18 "
                "--n-epochs 50 --batch-size 128 --task-il-train False --no-aug True "
                "--derpp-enable True --disable-wandb").split()
    assert b==2 and not reg
    return (f"--seed {seed} --benchmark class_incremental --task CIFAR100 --model ALEXNET "
            "--n-epochs 200 --batch-size 64 --task-il-train True --gpm-schedule True --pc-valid 0.05 "
            "--lr-patience 6 --lr-factor 2 --lr-min 1e-5 --no-aug True --freeze-norm True --derpp-enable False "
            "--optimizer fogo --lr 0.001 --head-update-scale 0.01 --fogo update_scale=0.02 "
            "--fogo lt_grad_cov=True --fogo lt_act_decay=0.9 --fogo frozen_budget_ratio=0.5 --disable-wandb").split()


class Images(torch.utils.data.Dataset):
    """Reuse a bilinearly resized copy. The original train transforms still draw each flip."""
    def __init__(self,directory,transform):
        book=json.loads(Path("data/index.json").read_text())
        self.rows=book["index"][Path(directory).name]
        self.classes=book["labels"]
        self.targets=[label for _,label in self.rows]
        self.pixels=np.load("data/pixels.npy",mmap_mode="r")
        self.transform=transform
        self.cache={} if len(transform.transforms)==3 else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        idx,y=self.rows[i]
        v=self.transform(Image.fromarray(self.pixels[idx])),y
        if self.cache is not None:
            self.cache[i]=v
        return v


def cached_dataset(original):
    class Fixed(original):
        def __init__(self,*args,**kw):
            kw["download"]=False
            super().__init__(*args,**kw)
            transforms=self.transform.transforms
            if len(transforms)==2:
                assert type(transforms[0]).__name__=="ToTensor" and type(transforms[1]).__name__=="Normalize"
                buf=torch.from_numpy(self.data).permute(0,3,1,2).contiguous().float().div_(255.)
                self.saved=transforms[1](buf)
                assert torch.equal(self.saved[0],super().__getitem__(0)[0])
            else:
                self.saved=None

        def __getitem__(self,i):
            return (self.saved[i],self.targets[i]) if self.saved is not None else super().__getitem__(i)
    return Fixed


def init(job,logger):
    b,reg,order,seed,arm=job
    assert arm in (0,1)
    directory=root/"source"/repos[b]
    sys.path.insert(0,str(directory))
    sys.modules["wandb"]=logger
    spec=importlib.util.spec_from_file_location("runner",directory/"train.py")
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    config=importlib.import_module("config")
    task=importlib.import_module("task")
    assert Path(task.__file__).parent==Path(config.__file__).parent==directory
    previous=sys.argv
    sys.argv=["run.py",*settings(b,reg,order,seed)]
    try:
        cfg=config.get_config()
    finally:
        sys.argv=previous
    cfg.GPU=True
    cfg.device="cuda:0"
    assert cfg.disable_wandb and cfg.seed==seed and cfg.optimizer=="fogo"
    assert cfg.n_epochs==[15,20,200,50][b] and cfg.batch_size==[32,128,64,128][b]
    assert cfg.lr==[5e-5,.002,.001,.005][b] and cfg.clip_grad_norm==[1.,2.,0.,0.][b]
    assert [cfg.er["enable"],cfg.ewc["enable"],cfg.der_plus_plus["enable"]]==[reg==1,reg==2,reg==3]
    if reg==3:
        opt=cfg.der_plus_plus
        assert [opt[k] for k in ["buffer_size","replay_batch_size","alpha","beta","temperature"]]==(
            [100,32,.1,.5,1.] if b==0 else [200,16,.25,.25,2.] if b==1 else [500,32,.1,.5,2.])
    if reg==2:
        assert cfg.ewc["lambda"]==5000 and cfg.ewc["mode"]=="online" and cfg.ewc["n_samples"]==1024
    if reg==1:
        assert [cfg.er[k] for k in ("buffer_size","replay_batch_size","alpha")]==[100,32,1.]
    if b==0:
        assert cfg.pretrained and cfg.order_idx==order
        task.datasets.ImageFolder=Images
    elif b==1:
        assert cfg.task=="CIFAR10" and cfg.task_order=="main"
        task.datasets.CIFAR10=cached_dataset(task.datasets.CIFAR10)
    else:
        assert cfg.no_aug
        if b==2:
            assert cfg.task_il_train and cfg.gpm_schedule and cfg.freeze_norm
            assert cfg.fogo["lt_grad_cov"] and cfg.fogo["lt_act_decay"]==.9
            assert cfg.fogo['frozen_budget_ratio']==.5 and cfg.fogo["update_scale"]==.02
        else:
            assert not cfg.task_il_train and not cfg.gpm_schedule and not cfg.fogo.get("lt_grad_cov",False)
            assert cfg.pc_valid==0 and cfg.model=="RESNET18"
        # The pinned upstream parser sets no_aug but the dataset ignores it.
        task.get_train_transform=task.get_test_transform
        task.datasets.CIFAR100=cached_dataset(task.datasets.CIFAR100)
    if arm==1:
        cfg.optimizer="matrix"
    random.seed(seed)
    return cfg,task,runner


def describe(ds,job):
    b,reg,order,seed,arm=job
    sizes=[len(t) for t in ds._train_datasets]
    counts=[len(t) for t in ds._task_test_datasets]
    names=ds._task_schedule
    if b==0:
        assert names==schedules[order] and sum(counts)+sum(sizes)==9991
        one,two=ds._train_datasets[0].dataset,ds._task_test_datasets[0].dataset
        for a,c in zip(one.datasets,two.datasets):
            assert not set(a.indices).intersection(c.indices)
            assert len(a)+len(c)==len(a.dataset)
    elif b==1:
        assert sizes==[10000]*5 and counts==[2000]*5
        assert [list(map(int,r)) for r in names]==[list(range(i,i+2)) for i in range(0,10,2)]
    elif b==2:
        assert sizes==[4750]*10 and counts==[1000]*10
        for train,val in zip(ds._train_datasets,ds._valid_datasets):
            assert len(val)==250 and not set(train.indices).intersection(val.indices)
        assert sorted(int(v) for r in names for v in r)==list(range(100))
    else:
        assert sizes==[5000]*10 and counts==[1000]*10
        assert sorted(int(v) for r in names for v in r)==list(range(100))
    assert ds.n_chunks==[4,5,10,10][b]
    return dict(train=sizes,tests=counts,sequence=names if b==0 else [sorted(map(int,z)) for z in names])
