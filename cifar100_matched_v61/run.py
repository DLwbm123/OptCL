import sys
from pathlib import Path
import json
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT,Sequence,Images
from response_optimizer.engine import train
from response_optimizer.upstream import load
from response_optimizer.stream import RecomputeStep


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    trial = OUT.parent/"cifar100_repeat_v60"
    assert (trial/"exit.txt").read_text().strip()=="0"
    checked = json.loads((trial/"repeat.json").read_text())
    assert checked["old"]==checked["current"] and len(checked["old"])==2
    reference = load(deterministic=True)
    seq = Sequence(Images("train"),42)

    def controller(arm,model,panel):
        if arm=="fogo":
            return None
        group = model.fc.out_features//10 - 1
        return RecomputeStep(model,panel,lambda:seq.train.batches(seq.fit[group]))

    for arm in ("fogo","lifted"):
        file = OUT/f"316100-{arm}.json"
        if not file.is_file() or len(json.loads(file.read_text())["stages"])<10:
            train(seq,316100,arm,file,reference,controller)
        if arm=="fogo":
            assert json.loads(file.read_text())["matrices"]["raw"][:2]==checked["old"]
