"""One shared two-task path per setting. Classifier state is not refit."""
import gc
import json
from pathlib import Path
import sys
import torch
import numpy as np
import transformers

here = Path.cwd()
sys.path.insert(0,str(here.parent))
from response_optimizer.cifar import now, record, strict
from control import remember, intervene, pack, write
from classification import Text, Vision
from dense import Segment, Policy


def run(cfg,key):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    start = now()
    if key in ("cnn","transformer"):
        t = Vision(cfg,key)
    else:
        t = {"language":Text,"segmentation":Segment,"policy":Policy}[key](cfg)
    params = t.shared+t.comp
    expected = cfg[key if key in cfg else "vision"]["steps"]
    steps = []
    steps.append(t.train(0))
    assert steps[-1]==expected
    first = t.evaluate()
    assert len(first)==1
    anchor = pack(params)
    train1 = now()-start
    with strict():
        history = remember(params,t.observe,cfg["groups"])
    assert torch.equal(anchor,pack(params))
    duration = now()-start-train1
    print("stage",cfg["settings"].index(key)+1,1,round(train1,2),flush=True)
    mark = now()
    steps.append(t.train(1))
    assert steps[-1]==expected
    full = pack(params)
    base = t.evaluate()
    train2 = now()-mark
    mark = now()
    with strict():
        points,audit = intervene(t.shared,t.comp,anchor,history,t.observe,cfg)
    assert torch.equal(full,pack(params))
    duration += now()-mark
    out = {}
    for arm in cfg["arms"]:
        write(params,points[arm])
        out[arm] = t.evaluate()
        assert len(out[arm])==2 and all(0<=v<=100 for v in out[arm])
    write(params,full)
    assert out["base"]==base==t.evaluate()
    return dict(setting=key, seed=cfg["seed"],order=cfg["order"],split="development",
                initial=first[0],scores=out,steps=steps,seconds=now()-start,
                controller_seconds=duration,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                audit=audit)


if __name__=="__main__":
    cfg = json.loads(Path("lock.json").read_text())
    assert cfg["frozen"] and cfg["tasks"]==2 and cfg["split"]=="development"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.mha.set_fastpath_enabled(False)
    record("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                                  gpu=torch.cuda.get_device_properties(0).name,
                                  transformers=transformers.__version__))
    for i,key in enumerate(cfg["settings"],1):
        name = f"pair-{i}.json"
        if Path(name).exists():
            prev=json.loads(Path(name).read_text())
            assert prev["setting"]==key and prev["seed"]==cfg["seed"] and set(prev["scores"])==set(cfg["arms"])
            continue
        result = run(cfg,key)
        record(name,result)
        print("stage",i,2,round(result["seconds"],2),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
