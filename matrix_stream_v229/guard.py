"""Local watchdog for a declared, sequential development experiment."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import time

cfg = json.loads(Path("plan.json").read_text())
start = int(Path("start.epoch").read_text())
deadline = min(start + cfg["max_seconds"], int(os.getenv("STOP_AT",start+86400))) - 90
assert cfg["frozen"] and cfg["development_only"]
assert 0 < cfg["max_seconds"] <= 86400 and cfg["max_bytes"] <= 1_000_000_000
assert os.environ["JOB"] == "run" and int(os.environ["DEVICE"]) == 7
def stop(signum, frame):
    raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)


def check():
    if time.time() >= deadline or shutil.disk_usage(".").free <= 50_000_000_000:
        raise RuntimeError("clock or free-space limit")
    size = int(sp.check_output(["du","-s","--block-size=1","."],text=True).split()[0])
    if size >= cfg["max_bytes"] - 60_000_000:
        raise RuntimeError("run directory limit")


for i, rule in enumerate(cfg["rules"]):
    assert cfg["devices"][i] == 7
    target = Path(f"results/run-{i}.json")
    if target.exists():
        old = json.loads(target.read_text())
        assert old["job"] == cfg["jobs"][i] and old["rule"] == rule
        continue
    check()
    available = int(sp.check_output(["nvidia-smi","-i","7","--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"],text=True))
    if available < 16000:
        raise RuntimeError("GPU memory margin")
    print("row",i,int(time.time()),flush=True)
    proc = sp.Popen(["python","-B","-u","study.py"], env=dict(os.environ,ROW=str(i)), start_new_session=True)
    Path("child.pid").write_text(str(proc.pid))
    try:
        while proc.poll() is None:
            check()
            try:
                proc.wait(12)
            except sp.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(8)
            except sp.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
    if proc.returncode or not target.is_file():
        raise SystemExit(proc.returncode or 1)
    done = json.loads(target.read_text())
    assert done["job"] == cfg["jobs"][i] and done["rule"] == rule
check()
