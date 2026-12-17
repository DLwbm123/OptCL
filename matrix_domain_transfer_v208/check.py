"""Check fixed head state and optimizer transfer on CPU, without test scores."""
import json
import os
import torch
from trial import previous,here,model,Fixed


def check():
    os.chdir(previous)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg=json.loads((here/"plan.json").read_text())
    prior_data=json.loads((previous/"phase4.json").read_text())
    assert cfg["order_seed"]==prior_data["pairs"] and cfg["split"]==prior_data["split"]
    z={}
    for kind in cfg["models"]:
        net=model(kind,494101,"cpu")
        ids=tuple(map(id,net.parameters()))
        prior=None
        for j in range(2):
            o=Fixed(net,j,cfg,9,prior)
            o.zero_grad()
            x=net(torch.randn(2,3,96,96))
            assert x.shape==(2,7)
            torch.nn.functional.cross_entropy(x,torch.tensor([1,3])).backward()
            o.step()
            prior,v=o.export()
            assert v["steps"]==1 and tuple(map(id,net.parameters()))==ids
            assert all(t.isfinite().all() for t in prior)
        z[kind]=dict(fixed=True,steps=2,matrices=v["matrices"],bytes=v["state"])
    (here/"checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)


if __name__=="__main__":
    check()
