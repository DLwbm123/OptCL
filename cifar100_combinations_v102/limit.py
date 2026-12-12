"""Attach a one-shot absolute wall-clock limit to an already started local worker."""
from pathlib import Path
import os
import select
import signal
import sys
import time

pid=int(sys.argv[1])
handle=os.pidfd_open(pid)
assert Path(f"/proc/{pid}/cwd").resolve()==Path.cwd()
assert Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:3]==[b"python",b"-u",b"run.py"]
cutoff=min(int(Path("end_epoch").read_text()),int(Path("start_epoch").read_text())+85700)
p=select.poll()
p.register(handle,select.POLLIN)
print("armed",pid,cutoff,flush=True)
if not p.poll(max(0,int((cutoff-time.time())*1000))):
    try:
        signal.pidfd_send_signal(handle,signal.SIGTERM)
        if not p.poll(20000):
            signal.pidfd_send_signal(handle,signal.SIGKILL)
    except ProcessLookupError:
        pass
os.close(handle)
print("disarmed",int(time.time()))
