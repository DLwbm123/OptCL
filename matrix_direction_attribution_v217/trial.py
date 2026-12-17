"""One neutral entry point, never import a second trainer into the reference interpreter."""
import os
import json
from pathlib import Path
import sys


def reference(plan,i):
    here=Path(__file__).resolve().parent
    source=here.parent/"transfer_matrix_v169"
    os.chdir(source)
    sys.path.insert(0,str(source))
    import importlib.util
    spec=importlib.util.spec_from_file_location("fixed_loop",source/"train.py")
    train=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train.configure("development")
    record=plan["jobs"][i]
    p,m,j,o,seed=record
    assert p==217 and plan["pairs"][j]==[o,seed] and plan["frozen"] and plan["replay_owner"] is None
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    assert train.cfg["rates"]==plan["reference_rates"]
    assert train.cfg["upstream"]==plan["source"] and train.cfg["epochs"]==plan["epochs"]
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    desc=dict(id=p,data="classes",split="development",pairs=plan["pairs"],arms={"99":"reference"})
    print("start",i,flush=True)
    result=train.run(desc,[m,j,99],train.Images("train"))
    assert result["job"]==[m,j,99] and result["sequence"] and result["gpu"]==4
    result["job"]=record
    result["device"]=result.pop("gpu")
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    print("done",i,round(result["elapsed"],2),flush=True)


if __name__=="__main__":
    plan=json.loads((Path(__file__).resolve().parent/"plan.json").read_text())
    row=int(os.environ["ROW"])
    if plan["rules"][row]=="reference":
        reference(plan,row)
    else:
        import controlled
        controlled.run()
