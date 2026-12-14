"""Launch in an isolated process group with a shared wall-time/storage limit."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

p = Path
lock = p("process.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
cfg = json.loads(p("lock.json").read_text())["bounds"]
start = p("start_epoch")
if not start.exists():
    start.write_text(str(int(time.time())))
deadline = int(start.read_text()) + cfg["seconds"]
mode = os.environ["JOB"]
assert mode in ("check", "train", "speed")
out = p(mode+".exit")
out.write_text("running")
def allowed():
    return (time.time() < deadline-40
            and int(subprocess.check_output(["du","-s","--block-size=1","."],
                                             text=True).split()[0]) < cfg["stop_bytes"]
            and shutil.disk_usage(".").free > 2_000_000_000)
assert allowed()
child = subprocess.Popen(["python", "-B", "-u", mode+".py"], start_new_session=True)
p(mode+".child").write_text(str(child.pid))
try:
    while child.poll() is None:
        if not allowed():
            raise TimeoutError("session budget")
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    out.write_text(str(child.returncode))
sys.exit(child.returncode)
