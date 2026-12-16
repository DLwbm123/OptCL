"""Run only explicitly listed rows. Preserve completed files and stop on failure."""
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess as sp
import sys
import time

limits=json.loads(Path("limits.json").read_text())
deadline=limits["start"]+limits["seconds"]
slot=os.environ["SLOT"]
device=int(os.environ["DEVICE"])
assert slot.isdigit() and device in (5,6)
lane="lane"+slot
hold=Path(lane+".lock").open("a+")
fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
checks=os.environ["JOB"]=="check"
queue=list(map(int,os.environ["ROWS"].split(",")))
assert len(set(queue))==len(queue)
if not checks:
    plan=json.loads(Path("plan.json").read_text())
    assert plan["frozen"] and len(plan["jobs"])<=limits["runs"]
    if min(queue)>=66:
        plan=json.loads(Path("supplement.json").read_text())
        assert plan["frozen"] and plan["start_id"]==limits["runs"] and len(plan["jobs"])==plan["runs"]==10
    assert all(plan["devices"][r-plan.get("start_id",0)]==device for r in queue)
    assert all(Path(f"results/check-{k}.json").exists() for k in plan["checks"])
exitfile=Path(lane+".exit")
exitfile.write_text("running")
resource.setrlimit(resource.RLIMIT_FSIZE,(4_000_000,4_000_000))


def healthy():
    if time.time()>deadline-110 or shutil.disk_usage(".").free<limits["free"]:
        return False
    return int(sp.check_output(["du","-s","--block-size=1","."],text=True).split()[0])<limits["stop_bytes"]-10_000_000


def run(r):
    entry="check" if checks else "run"
    with Path(entry+str(r)+".lock").open("a+") as key:
        fcntl.flock(key,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=Path(f"results/{entry}-{r}.json")
        if dest.exists():
            record=json.loads(dest.read_text())
            assert record["ok"] if checks else record["job"]==plan["jobs"][r-plan.get("start_id",0)]
            return 0
        assert healthy()
        free=int(sp.check_output(["nvidia-smi","-i",str(device),"--query-gpu=memory.free",
                                 "--format=csv,noheader,nounits"],text=True))
        assert free>8000
        print("row",r,time.time(),flush=True)
        proc=sp.Popen(["python","-B","-u",("check.py" if checks else "trial.py")],env=dict(os.environ,ROW=str(r)),start_new_session=True)
        Path(lane+".child").write_text(str(proc.pid))
        try:
            while proc.poll() is None:
                if not healthy():
                    raise TimeoutError("time or disk bound")
                try:
                    proc.wait(timeout=12)
                except sp.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
        if not proc.returncode:
            assert dest.exists()
        return proc.returncode


code=125
try:
    for r in queue:
        code=125
        code=run(r)
        if code:
            break
finally:
    exitfile.write_text(str(code))
sys.exit(code)
