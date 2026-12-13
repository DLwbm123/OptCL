"""Input routing only. No model evaluation or decisions here."""
import numpy as np
import torch
from common import root, Path, cfg, setup, save, record
from response_optimizer.cifar import Images, Sequence
from transfer_study_v104.language import load_input, partition


def route():
    images=Images("train")
    tokens,lens,lengths,labels,codes=load_input(root/"resources_v104","cpu")
    k=cfg["design"]+cfg["guard"]
    for order,_ in cfg["pairs"]:
        seq=Sequence(images,order)
        fit=seq.fit[1]
        y=seq.lut[images.y[fit]]
        ix=torch.stack([fit[y==c][:k] for c in range(10,20)],1).flatten()
        assert len(ix.unique())==10*k and torch.isin(ix,fit).all()
        x,t=zip(*images.batches(ix))
        save(Path(f"private/x{order}.pt"),dict(x=torch.cat(x).cpu(),
             y=seq.lut[torch.cat(t)].cpu()))
        classes,train,_=partition(labels,order)
        ix=train[1].reshape(15,80)[:,:k].T.flatten().copy()
        assert len(set(ix))==15*k and set(ix)<=set(train[1])
        save(Path(f"private/y{order}.pt"),dict(x=tokens[ix].clone(),
             lengths=lengths[ix].clone(),y=codes[labels[ix]],old_codes=codes[classes[0]]))
    record("results/environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
           gpu=torch.cuda.get_device_properties(0).name,counts=[10*k,15*k]))


if __name__=="__main__":
    setup()
    route()
