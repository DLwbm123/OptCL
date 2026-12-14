"""Frozen external configurations on the exact six v165 streams."""
from pathlib import Path
import sys
import torch
import gc
import json

sys.path.insert(0,str(Path.cwd().parent/"transfer_matrix_v163"))
import train as base


def main():
    c=base.cfg
    assert c["frozen"] and c["pairs"]==json.loads((Path("..")/c["parent"]/"lock.json").read_text())["pairs"]
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    ref=base.load(deterministic=True)
    inputs=base.Images("train")
    for order,seed in c["pairs"]:
        out=f"pair-{order}.json"
        if (Path("results")/out).exists():
            continue
        seq=base.Sequence(inputs,order)
        seq.fit[1]=base.ids2(seq)
        print("pair",order,seed,flush=True)
        data={}
        for arm in c["external"]:
            net=base.initialize(seed)
            observations=[]
            for stage in (0,1):
                base.expand(net,10*stage,seed)
                opt=ref(net,stage,arm,None) if arm=="muon" else torch.optim.Adam(net.parameters(),lr=2.5e-5)
                rec=base.run_phase(net,seq,stage,opt,seed,arm,inputs)
                if arm=="muon":
                    opt.end(c["steps"][stage])
                observations.append(rec)
                del opt
            data[arm]=observations
            del net
        base.write(out,dict(order=order,seed=seed,classes=seq.classes[:2].tolist(),split=seq.split,external=data))
        gc.collect()
        print("complete",order,flush=True)
    print("done",flush=True)


if __name__=="__main__":
    main()
