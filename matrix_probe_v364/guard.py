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
deadline = int((here/"start.epoch").read_text()) + 1800 - 120
assert __debug__ and os.environ["JOB"] == "run"


def stop(signum, frame):
    raise SystemExit(128 + signum)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free < 50_000_000_000:
        raise RuntimeError("clock or free space limit")
    # Relative directory names are not needed by child processes.
    sizes = {d:int(sp.check_output(["du","-s","--block-size=1","."],cwd=d,text=True).split()[0])
             for d in (here,)}
    if sum(sizes.values()) >= 800_000_000:
        raise RuntimeError("directory size limit")
    if (here/"hold").exists():
        raise RuntimeError("operator hold")


def one(i, script, artifact):
    dest = here/"results"/artifact
    if dest.exists():
        json.loads(dest.read_text())
        return
    check()
    uuid,free=sp.check_output(["nvidia-smi","-i",str(device),"--query-gpu=uuid,memory.free",
                               "--format=csv,noheader,nounits"], text=True).strip().split(",")
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"] and int(free)>8192
    print("phase",i,int(time.time()),"free",int(free),flush=True)
    proc=sp.Popen(["python","-B","-u",script],cwd=here)
    try:
        (here/"current").write_text(f"{i} {proc.pid}\n")
        sp.run(["ps","-ww","-p",",".join(map(str,[os.getppid(),os.getpid(),proc.pid])),"-o","pid,ppid,args"],check=True)
        try:
            proc.wait(timeout=2.5)
        except sp.TimeoutExpired:
            labels=sp.check_output(["nvidia-smi","-i",str(device),"--query-compute-apps=pid,process_name,used_gpu_memory","--format=csv"],text=True)
            for line in labels.splitlines():
                if line.startswith(str(proc.pid)+","):
                    print(line,flush=True)
        while proc.poll() is None:
            try:
                proc.wait(timeout=15)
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
    json.loads(dest.read_text())
    check()


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    check()
    one(0,"check.py","math.json")
    one(1,"study.py","run-0.json")
    one(2,"timing.py","timing.json")
    print("complete",int(time.time()),flush=True)
