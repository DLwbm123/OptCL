"""Isolated synthetic test for the sealed-evaluation aggregation code. No dataset I/O."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("BASE",str(Path.cwd()))
from response_optimizer.cifar import metrics,score
from response_optimizer.evaluation import final_audit
import audit
import decision


def test():
    torch.set_num_threads(1)
    group = dict(title="Synthetic audit",primary="block",head="within",transports=["within","whole"],
                 pairs=[[137,900001],[76,900002]],
                 arms=["block","frozen","fogo","adam","profile","vector"])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        audit.DATA = root
        decision.DATA = root
        for order,seed in group["pairs"]:
            classes = np.random.default_rng(order).permutation(100).reshape(10,10)
            torch.manual_seed(seed)
            matrix = []
            for g in range(1,11):
                y = torch.arange(g*10).repeat_interleave(100)
                z = torch.randn(len(y),10*g)
                z[torch.arange(len(y)),y] += 2.
                matrix.append(score(z,y))
            counts = final_audit(z,y,classes)
            for arm in group["arms"]:
                stage = dict(train=2.,update=1.,readout=1.,evaluate=1.,peak=150,state=100,
                             readout_bytes=20,retained=1,checks=[dict(kkt=0.)]*15,
                             standby=0,readout_one=20,readout_all=60)
                stages = [stage]*10
                if arm=="profile":
                    schedule = audit.read(audit.ROOT.parent/"cifar100_schedule_v52/schedule.json")
                    stages = [dict(stage,checks=[dict(a=a) for a in schedule[int(i>0)]]) for i in range(10)]
                heads = group["transports"]+(["unit"] if arm=="frozen" else ["raw","unit"])
                data = dict(arm=arm,seed=seed,order=order,classes=classes.tolist(),split="official",
                            steps=0 if arm=="frozen" else 600,train_per_task=5000,eval_per_task=1000,
                            stages=stages,matrices={h:matrix for h in heads},
                            endpoints={h:metrics(matrix) for h in heads},audit={h:counts for h in heads})
                (root/f"{seed}-{arm}.json").write_text(json.dumps(data))
        with contextlib.redirect_stdout(io.StringIO()):
            s = audit.evaluate("simulation",group)
            decision.describe(group,"simulation")
        d = json.loads((root/"simulation/decisions.json").read_text())
        assert not d["primary"] and all(v["p_report"]==1 for v in d["outcomes"].values())
        assert decision.holm({"a":.02,"b":.021,"c":.5})=={"a":.06,"b":.06,"c":.5}
        assert s["block/unit minus fogo/unit"]["classes"]["ties"]==100
        assert s["block/within minus fogo/within"]["classes"]["ties"]==100
        assert s["block/raw minus fogo/raw"]["paired"]["acc"]==(0.,0.,0.)
        # Positive shared-readout differences alone must never pass the joint
        # comparison. With six pairs the smallest two-sided exact p is 2/64.
        template = {k:0. for k in ("acc","aaa","af")}
        names = ["block/raw","fogo/raw","block/unit","fogo/unit"]
        names += [arm+"/within" for arm in group["arms"]]
        m = {k:[template.copy() for _ in range(6)] for k in names}
        for i,row in enumerate(m["block/within"]):
            row["acc"] = 3.+i/10
        assert not decision.tests(group,m)[1]
        for i,row in enumerate(m["block/raw"]):
            row["acc"] = 3.+i/10
        results,passes = decision.tests(group,m)
        assert passes and all(r["p_report"]==2/64 for r in list(results.values())[:2])
    print("Independent metric, order indexing, task confusion and pairing audit passed on artificial logits.")


if __name__=="__main__":
    test()
