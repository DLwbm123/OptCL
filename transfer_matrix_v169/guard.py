"""One clock for all development interventions and restarts. No saved weights."""
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

cfg = json.loads(Path("lock.json").read_text())["bounds"]
slot = os.environ["SLOT"]
assert slot.isdigit()
label = "lane"+slot
lock = Path(label+".lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
job = os.environ["JOB"]
assert job in ("check","train")
assert Path("start_epoch").is_file()
deadline = min(int(Path("start_epoch").read_text())+cfg["seconds"],
               int(Path("stop_epoch").read_text()))
exit_file = Path(label+".exit")
exit_file.write_text("running")


def healthy():
    size = int(subprocess.check_output(["du","-s","--block-size=1","."],text=True).split()[0])
    return (time.time() < deadline-85 and size < cfg["stop_bytes"]-10_000_000
            and shutil.disk_usage(".").free > cfg["free"])


if not healthy():
    exit_file.write_text("125")
    raise RuntimeError("clock or storage")
resource.setrlimit(resource.RLIMIT_FSIZE,(4_000_000,4_000_000))
p = subprocess.Popen(["python","-B","-u",job+".py"],start_new_session=True)
Path(label+".child").write_text(str(p.pid))
try:
    while p.poll() is None:
        if not healthy():
            raise TimeoutError("clock or storage")
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
finally:
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:
            p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
    exit_file.write_text(str(p.returncode))
sys.exit(p.returncode)
