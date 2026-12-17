"""Submit one finite lane behind an existing GPU lane, without a persistent scheduler."""
import fcntl
import json
import os
from pathlib import Path
import signal
import time

plan=json.loads(Path("plan.json").read_text())
assert plan["frozen"] and os.environ["JOB"]=="run"
slot=int(os.environ["SLOT"])
rows=list(map(int,os.environ["ROWS"].split(",")))
assert [slot,int(os.environ["DEVICE"]),rows] in plan["queue"]
earlier=Path(os.environ.pop("BEFORE"))
assert earlier.is_file() and earlier.suffix==".lock"
seconds=int(plan["start"]+plan["seconds"]-time.time())-120
assert seconds>0
signal.alarm(seconds)
with earlier.open("r") as f:
    print("queued",slot,flush=True)
    fcntl.flock(f,fcntl.LOCK_SH)
signal.alarm(0)
print("released",slot,flush=True)
os.execvp("bash",["bash","start.sh"])
