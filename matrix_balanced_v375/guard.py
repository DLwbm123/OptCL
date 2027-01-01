"""A serial queue with an independent wall-clock and storage guard."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time

here = Path(__file__).resolve().parent
device=int(os.environ["DEVICE"])
plan=json.loads((here/"plan.json").read_text())
start=int((here/"start.epoch").read_text())
deadline=start+min(plan["max_seconds"],28800)-120
assert __debug__ and os.environ["JOB"]=="run" and len(plan["jobs"])==256


def stop(signum, frame):
    raise SystemExit(128 + signum)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free < 50_000_000_000:
        raise RuntimeError("clock or free space limit")
    size=int(sp.check_output(["du","-s","--block-size=1","."],text=True).split()[0])
    if size >= 1_800_000_000:
        raise RuntimeError("directory size limit")
    if (here/"hold").exists():
        raise RuntimeError("operator hold")


def verify(i,path):
    obj=json.loads(path.read_text())
    if i==-2:
        assert obj["steps_per_arm"]==300 and len(obj["blocks"])==36 and obj["device"]==device
        return
    if i==-1:
        assert obj["error"]<3e-8 and obj["identity"]==obj["resume"]==0
        return
    job=plan["jobs"][i]
    assert obj["row"]==i and obj["job"]==job and obj["device"]==device
    assert obj["split"]==plan["split"] and obj["version"]==375
    assert len(obj["stages"])==4 and obj["tick"]==(780 if job[1]>=0 else 750)
    assert obj["max_gram"] < .001


def one(i):
    dest = here/"results"/("timing.json" if i==-2 else ("math.json" if i==-1 else f"run-{i}.json"))
    if dest.exists():
        verify(i,dest)
        return
    check()
    uuid,free=sp.check_output(["nvidia-smi","-i",str(device),"--query-gpu=uuid,memory.free",
                               "--format=csv,noheader,nounits"],text=True).strip().split(",")
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"] and int(free)>8192
    print("row",i,int(time.time()),"free",int(free),flush=True)
    proc=sp.Popen(["python","-B","-u","timing.py" if i==-2 else ("check.py" if i==-1 else "study.py")],cwd=here,env=dict(os.environ,ROW=str(i)))
    try:
        (here/"current").write_text(f"{i} {proc.pid}\n")
        sp.run(["ps","-ww","-p",",".join(map(str,[os.getppid(),os.getpid(),proc.pid])),"-o","pid,ppid,args"],check=True)
        try:
            proc.wait(timeout=5.)
        except sp.TimeoutExpired:
            labels=sp.check_output(["nvidia-smi","-i",str(device),"--query-compute-apps=pid,process_name,used_gpu_memory","--format=csv"],text=True)
            for line in labels.splitlines():
                if line.startswith(str(proc.pid)+","):
                    print(line,flush=True)
        while proc.poll() is None:
            try:
                proc.wait(timeout=30)
            except sp.TimeoutExpired:
                check()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=6)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode or not dest.is_file():
        raise SystemExit(proc.returncode or 1)
    verify(i,dest)
    check()


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    check()
    one(-1)
    one(-2)
    for i in range(len(plan["jobs"])):
        one(i)
    print("complete",int(time.time()),flush=True)
