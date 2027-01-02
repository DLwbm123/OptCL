"""Independent lane watchdog. All jobs share the same clock and storage bound."""
import json
import os
import signal
import subprocess as sp
import time
from pathlib import Path
from records import config, storage, verify, paired

here = Path(__file__).resolve().parent
cfg = config()
lane = int(os.environ["LANE"])
audit_run = os.environ.get("NUMERIC_CHECK", "0") == "1"
prefix = "strict-" if audit_run else ""
run_dir = here/"check" if audit_run else here
device = os.environ["DEVICE"]
assert os.environ["JOB"] == "run" and lane in (0,1)
assert json.loads((run_dir/"slots.json").read_text())[str(lane)] == int(device)


def stop(signum, frame):
    raise SystemExit(128 + signum)


def execute(i):
    storage(here, cfg)
    uuid, free = sp.check_output(["nvidia-smi", "-i", device,
                                 "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                                 text=True).strip().split(",")
    assert uuid == os.environ["CUDA_VISIBLE_DEVICES"] and int(free) > cfg["min_free_mib"]
    print("row", i, int(time.time()), "free", int(free), flush=True)
    proc = sp.Popen(["python", "-B", "-u", "study.py"], cwd=here, env=dict(os.environ, ROW=str(i)))
    try:
        (run_dir/f"current-{lane}").write_text(f"{i} {proc.pid}\n")
        sp.run(["ps", "-ww", "-p", ",".join(map(str, [os.getppid(), os.getpid(), proc.pid])),
                "-o", "pid,ppid,args"], check=True)
        inspected = False
        while proc.poll() is None:
            try:
                proc.wait(timeout=50 if inspected else 16)
            except sp.TimeoutExpired:
                storage(here, cfg)
                if not inspected:
                    labels = sp.check_output(["nvidia-smi", "-i", device,
                                               "--query-compute-apps=pid,process_name,used_gpu_memory",
                                               "--format=csv"], text=True)
                    for line in labels.splitlines():
                        if line.startswith(str(proc.pid)+","):
                            print(line, flush=True)
                            inspected = True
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
    storage(here, cfg)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    storage(here, cfg)
    if audit_run:
        from control import eligible
        eligible(here)
    for i in cfg["lanes"][lane]:
        path = here/"results"/f"{prefix}run-{i}.json"
        if not path.exists():
            execute(i)
        verify(cfg, i, json.loads(path.read_text()))
    completed = [json.loads(f.read_text()) for f in sorted((here/"results").glob(prefix+"run-*.json"))]
    if audit_run:
        assert all(x["deterministic"] for x in completed)
    paired(completed)
    print("complete", lane, int(time.time()), flush=True)
