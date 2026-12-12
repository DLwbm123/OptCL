"""CPU checks on artificial tokens. No training labels, held-out text or images used as targets."""
from pathlib import Path
import json
import os
import sys
import torch
import torch.nn.functional as F
from language import Language,last_scores,partition

os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
here=Path.cwd()
sys.path.insert(0,str(here.parent))
from response_control import Window


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((here/"lock.json").read_text())
    task=Language(here.parent/"resources_v104",cfg["language"],device="cpu")
    task.reset(123456,765432)
    task.start(0)
    assert len(task.fit)==len(task.valid)==10 and len(task.panel_ids)==120
    assert len(task.tokens)==15000
    print("token coverage and length",len(task.codes),int(task.lens.max()))
    print("parameter counts",sum(p.numel() for p in task.model.parameters()),sum(p.numel() for p in task.writable))
    tokens=torch.tensor([[120,53,801,1288,0,0],[177,66,87,5,18,171]])
    lengths=torch.tensor([4,6])
    with torch.no_grad():
        source=last_scores(task.model,tokens,lengths)
        full=task.model(tokens,use_cache=False).logits
        assert torch.equal(source,full[torch.arange(2),lengths-1].float())
        original=last_scores(task.model,tokens[:,:4],torch.full((2,),4))
        torch.testing.assert_close(source[0],original[0],rtol=.01,atol=.125)
    closure=lambda:F.cross_entropy(last_scores(task.model,tokens,lengths),torch.tensor([5,6]))
    controller=Window(task.writable)
    controller.remember(closure)
    controller.begin()
    task.opt.zero_grad(set_to_none=True)
    (-closure()).backward()
    assert all(p.grad is not None for p in task.writable)
    task.opt.step()
    log=controller.commit(lambda:F.cross_entropy(last_scores(task.model,tokens,lengths),torch.tensor([7,8])))
    assert log["history"]==1 and log["length"]>0.
    assert all(not p.requires_grad and p._version==v for p,v in task.frozen)
    task.reset(123456,765432)
    assert torch.equal(source,last_scores(task.model,tokens,lengths))
    print("full output vs last token, right padding, gradient, tied weights, exact reset OK")


if __name__=="__main__":
    main()
