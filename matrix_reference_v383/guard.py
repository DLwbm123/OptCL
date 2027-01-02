"""A serial queue with an independent wall-clock and storage guard."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time
from records import verify, validate, prerequisite

here = Path(__file__).resolve().parent
device=int(os.environ["DEVICE"])
plan=json.loads((here/"plan.json").read_text())
start=int((here/"start.epoch").read_text())
deadline=start+min(plan["max_seconds"],32400)-120
assert __debug__ and os.environ["JOB"]=="run" and len(plan["jobs"])==18 and plan["datasets"]==["PACS"]


def stop(signum, frame):
    raise SystemExit(128 + signum)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free < 50_000_000_000:
        raise RuntimeError("clock or free space limit")
    size=int(sp.check_output(["du","-s","--block-size=1","."],text=True).split()[0])
    if size >= 2_000_000_000:
        raise RuntimeError("directory size limit")
    if (here/"hold").exists():
        raise RuntimeError("operator hold")


def execute(i,script):
    check()
    uuid,free=sp.check_output(["nvidia-smi","-i",str(device),"--query-gpu=uuid,memory.free",
                               "--format=csv,noheader,nounits"],text=True).strip().split(",")
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"] and int(free)>8192
    print("row",i,int(time.time()),"free",int(free),flush=True)
    proc=sp.Popen(["python","-B","-u",script],cwd=here,env=dict(os.environ,ROW=str(i)))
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
    if proc.returncode:
        raise SystemExit(proc.returncode)
    check()


def one(i):
    dest = here/"results"/f"run-{i}.json"
    if dest.exists():
        verify(i,dest)
        return
    execute(i,"study.py")
    verify(i,dest)
    check()


if __name__=="__main__":
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    check()
    assert validate() == plan
    gate=prerequisite()
    print("accepted",gate["seeds"],flush=True)
    for d in ("visual_benchmark_v170",):
        for f in ("index.json","pixels.npy"):
            assert (here.parent/d/"data"/f).is_file()
    for i in range(len(plan["jobs"])):
        one(i)
    print("complete",int(time.time()),flush=True)
