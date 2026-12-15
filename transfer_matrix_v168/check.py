"""Small algebra and write checks. Does not open the CIFAR files."""
from pathlib import Path
import importlib.util
import copy
import json
import torch
import os


def module(name,path):
    info = importlib.util.spec_from_file_location(name,path)
    code = importlib.util.module_from_spec(info)
    info.loader.exec_module(code)
    return code


runner = module("pilot",Path("train.py"))
from history import cfg,base,configure,MultiStep,AllExits
prior = module("earlier",runner.previous/"check.py")


def test():
    parent = json.loads((runner.previous/"lock.json").read_text())
    for k in parent.keys() & cfg.keys() - {"parent","study","bounds"}:
        assert parent[k]==cfg[k],k
    phase = json.loads(Path("phase"+os.environ["ROUND"]+".json").read_text())
    assert phase["id"]==int(os.environ["ROUND"]) and phase["frozen"]
    jobs = [tuple(j) for s in phase["slots"].values() for j in s["work"]]
    assert len(set(jobs))==len(jobs)
    assert all(pair[0] not in (5901,5902) and pair[1] not in (480101,480102) for pair in phase["pairs"])
    if not phase["id"]:
        assert set(jobs)=={(m,p,a) for p in range(2) for m in [0,1] for a in (range(5) if m else [0])}
    configure("development")
    torch.manual_seed(139301)
    dense = prior.dense_check()
    cfg["steps"]=[42,42]
    errors = []
    for k,width in [(1,20),(9,49)]:
        net = prior.Tiny(k,width).cuda()
        bank = prior.tiny_bank(k,width)
        other = copy.deepcopy(net)
        before = MultiStep(net,25,bank.left,AllExits(net,bank,25,k))
        after = runner.Change(other,25,bank,runner.Measure(other,bank,25,k,1),1)
        sig = after.signatures()
        for _ in range(42):
            for a,b in zip(net.parameters(),other.parameters()):
                if a.grad is None:
                    a.grad,b.grad = torch.empty_like(a),torch.empty_like(b)
                a.grad.normal_(std=.01)
                b.grad.copy_(a.grad)
            for head in (net.fc,other.fc):
                for p in head.parameters():
                    p.grad[:-10].zero_()
            before.step()
            after.step()
        after.verify(sig)
        after.rule.report(other,after.parts)
        errors.append(max((a-b).abs().max().item() for a,b in zip(net.parameters(),other.parameters())))
        del before,after
    assert max(errors)<1e-6
    extra = {}
    if phase["id"]:
        from design import validate
        extra = validate(phase,prior)
    result = dict(gate="pass",no_images=True,base_max_error=max(errors),dense=dense,**extra)
    base.write(f"check-{phase['id']}.json",result)
    print(result,flush=True)


if __name__=="__main__":
    test()
