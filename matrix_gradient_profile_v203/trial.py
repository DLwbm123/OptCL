"""Two parameter-only rules combined with an external training method."""
import contextlib
import json
import os
from pathlib import Path
import torch
from adapter import Matrix,root,loop,original

here=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(root/"matrix_channel_path_v186"))
from channel_path import Study
from development import setup


class PairedStudy(Study):
    def log(self,record,**kw):
        first=not self.stages
        super().log(record,**kw)
        if first and self.stages:
            # This read-only condition can only reject an unmatched run.
            # Nothing here is passed to the optimizer or used to choose a setting.
            expected={83101:[.622],83102:[.684]}
            assert self.stages[0]["all"]==expected[self.job[3]], "first task trajectory mismatch"
            loop.progress("matched",1)


def run():
    plan=json.loads((here/"plan.json").read_text())
    i=int(os.environ["ROW"])
    job,rule=plan["jobs"][i],plan["rules"][i]
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert plan["frozen"] and job[0]==3 and plan["target"]==.0002 and rule in ("origin","drift")
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/"aligned"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Matrix
        setup(loop,plan,original)
        study=PairedStudy(job,rule)
        study.plan=plan
        result=study.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
