"""Bounded, sequential queue. Only complete rows can be reused after a restart."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time

here = Path(__file__).resolve().parent
device=int(os.environ["DEVICE"])
deadline = int((here/"start.epoch").read_text()) + 7200 - 120
assert __debug__ and os.environ["JOB"] == "run"


def stop(signum, frame):
    raise SystemExit(128 + signum)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free < 50_000_000_000:
        raise RuntimeError("clock or free space limit")
    # Relative directory names are not needed by child processes.
    sizes = {d:int(sp.check_output(["du","-s","--block-size=1","."],cwd=d,text=True).split()[0])
             for d in (here,)}
    if sum(sizes.values()) >= 1_800_000_000:
        raise RuntimeError("directory size limit")
    if (here/"hold").exists():
        raise RuntimeError("operator hold")


def verify(d, row, target):
    obj = json.loads(target.read_text())
    plan=json.loads((d/"plan.json").read_text())
    if row == 28:
        assert obj["version"] == 363 and len(obj["blocks"]) == 50
        return
    assert obj["device"]==device and obj["row"]==row and len(obj["stages"])==4
    assert obj["rule"]==plan["rules"][row] and obj["job"]==plan["jobs"][row]
    assert sum(s["steps"] for s in obj["stages"])==780
    assert all(s["stage"] == t for t,s in enumerate(obj["stages"],1))


def one(d, row):
    target = d/"results"/("timing.json" if row==28 else f"run-{row}.json")
    if target.exists():
        verify(d,row,target)
        return
    check()
    uuid, free = sp.check_output(["nvidia-smi","-i",str(device),"--query-gpu=uuid,memory.free",
                                  "--format=csv,noheader,nounits"],text=True).strip().split(",")
    if uuid != os.environ["CUDA_VISIBLE_DEVICES"] or int(free) <= 8192:
        raise RuntimeError("device or free memory changed")
    print("row",row,int(time.time()),"free",int(free),flush=True)
    proc = sp.Popen(["python","-B","-u","timing.py" if row==28 else "study.py"], cwd=d, env=dict(os.environ,ROW=str(row)))
    try:
        (here/"child.pid").write_text(str(proc.pid))
        (here/"current").write_text(f"{1 if d==here else 2} {row} {proc.pid}\n")
        sp.run(["ps","-ww","-p",",".join(map(str,[os.getppid(),os.getpid(),proc.pid])),"-o","pid,ppid,args"],check=True)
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
    check()
    print("begin",int(time.time()),flush=True)
    with (here/"results"/"math.json").open("w") as f:
        sp.run(["python","-B","check.py"],stdout=f,check=True,timeout=180)
    print("checks", (here/"results"/"math.json").read_text().strip(),flush=True)
    for i in range(29):
        one(here,i)
    print("complete",int(time.time()),flush=True)
    check()
