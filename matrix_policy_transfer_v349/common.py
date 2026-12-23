"""One shared card, one host control thread. No CPU environment workers."""
import os
import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root/"plan.json").read_text())
def setup():
    assert __debug__ and int(os.environ["DEVICE"]) == plan["device"]
    if hasattr(os, "sched_getaffinity"):
        ids=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,{ids[os.getpid()%len(ids)]})
    (root/"child.pid").write_text(str(os.getpid()))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert str(prop.uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(5*1024**3/prop.total_memory)
    import warp as wp
    wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    wp.config.quiet=True
    wp.init()
    wp.set_device("cuda:0")
    assert wp.get_device().is_cuda
    print("ready",prop.name,torch.__version__,wp.__version__,os.getpid(),flush=True)

def remaining():
    return int((root/"init.time").read_text())+plan["max_seconds"]-time.time()

def resources():
    import subprocess
    vals=subprocess.check_output(["nvidia-smi","-i",str(plan["device"]),
        "--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True).splitlines()
    used=[int(x.split(",")[1]) for x in vals if x.split(",")[0].strip()==str(os.getpid())]
    import torch
    free=int(torch.cuda.mem_get_info()[0]/2**20)
    own=max(used,default=0)
    size=int(subprocess.check_output(["du","-sb","."],text=True).split()[0])
    assert own and own < plan["max_mib"] and free>plan["free_reserve_mib"],(own,free)
    assert size < plan["max_dir_bytes"],size
    return dict(used_mib=own,free_mib=free,dir_bytes=size,remaining=int(remaining()))

def save(name,obj):
    path=root/name
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n")
    tmp.replace(path)
