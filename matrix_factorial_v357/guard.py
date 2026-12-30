"""Bounded, sequential queue. Only complete rows can be reused after a restart."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time

here = Path(__file__).resolve().parent
second = here.parent / "matrix_domain_allocation_v358"
deadline = int((here/"start.epoch").read_text()) + 43200 - 120
assert __debug__ and os.environ["JOB"] == "run" and os.environ["DEVICE"] == "2"


def stop(signum, frame):
    raise SystemExit(128 + signum)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free < 50_000_000_000:
        raise RuntimeError("clock or free space limit")
    # Relative directory names are not needed by child processes.
    sizes = {d:int(sp.check_output(["du","-s","--block-size=1","."],cwd=d,text=True).split()[0])
             for d in (here, second) if d.exists()}
    if sum(sizes.values()) >= 1_800_000_000 or sizes.get(second,0) >= 920_000_000:
        raise RuntimeError("directory size limit")
    if (here/"hold").exists():
        raise RuntimeError("operator hold")


def verify(d, row, target):
    obj = json.loads(target.read_text())
    assert obj["device"] == 2
    if d == here:
        assert obj["split"] == "development"
        assert obj["row"] == row and len(obj["stages"]) == 10
        assert obj["penalty_on"] == (row >= 6)
        assert row < 6 or obj["pair_first_match"]
        assert all(s["steps"] == 540 for s in obj["stages"])
    else:
        plan = json.loads((d/"plan.json").read_text())
        assert obj["split"] == plan["split"] == "decision"
        assert len(obj["stages"]) == 4 and obj["job"] == plan["jobs"][row]
        assert obj["rule"] == plan["rules"][row]
    assert all(s["stage"] == t for t,s in enumerate(obj["stages"],1))


def one(d, row):
    target = d/"results"/f"run-{row}.json"
    if target.exists():
        verify(d,row,target)
        return
    check()
    uuid, free = sp.check_output(["nvidia-smi","-i","2","--query-gpu=uuid,memory.free",
                                  "--format=csv,noheader,nounits"],text=True).strip().split(",")
    if uuid != os.environ["CUDA_VISIBLE_DEVICES"] or int(free) <= 8192:
        raise RuntimeError("device or free memory changed")
    print("row",row,int(time.time()),"free",int(free),flush=True)
    proc = sp.Popen(["python","-B","-u","study.py"], cwd=d, env=dict(os.environ,ROW=str(row)))
    try:
        (here/"child.pid").write_text(str(proc.pid))
        (here/"current").write_text(f"{1 if d==here else 2} {row} {proc.pid}\n")
        while proc.poll() is None:
            try:
                proc.wait(timeout=25)
            except sp.TimeoutExpired:
                check()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode or not target.is_file():
        raise SystemExit(proc.returncode or 1)
    verify(d,row,target)
    check()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    print("begin 1",int(time.time()),flush=True)
    # Test the main contrast early while covering all predeclared cells.
    for i in (4,5,0,1,2,3,10,11,6,7,8,9):
        one(here,i)
    print("complete 1",int(time.time()),flush=True)
    if (second/"ready").exists():
        print("begin 2",int(time.time()),flush=True)
        (second/"results").mkdir(exist_ok=True)
        for i in range(120):
            one(second,i)
        print("complete 2",int(time.time()),flush=True)
    else:
        print("stage 2 not staged yet; rerun queue after validating its sources",flush=True)
    check()
