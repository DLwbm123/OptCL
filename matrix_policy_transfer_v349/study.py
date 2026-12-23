"""Entry for bounded calibration and the approved GPU comparison."""
import os
from common import setup
setup()
import torch
import warp as wp

stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    if os.environ["JOB"]=="test":
        from calibrate import speed
        speed()
    elif os.environ["JOB"]=="run":
        from experiment import run
        run()
    elif os.environ["JOB"]=="verify":
        from check2 import run_check
        run_check()
    else:
        raise ValueError("unknown job")
