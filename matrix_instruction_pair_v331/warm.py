"""Small early image cache while the full official COCO archives are in transit."""
from concurrent.futures import ThreadPoolExecutor
import json,threading,time,shutil
from pathlib import Path
import requests
from stream import build

cfg=json.loads(Path("plan.json").read_text())
base=Path("assets")
head=base/"head"
head.mkdir(exist_ok=True)
state=threading.local()
sequence={}
for k in range(2):
    batches,ev=build(cfg,base,k)
    for x in [s for b in batches for h in b for s in h]+ev:
        p=Path(x["image"])
        sequence[p.name]=p.parent.name
assert len(sequence)<=4700
lock=threading.Lock()
total=sum(p.stat().st_size for p in head.glob("*.jpg"))
def image(item):
    global total
    name,kind=item
    out=head/name
    if out.exists() or (base/(kind+'.zip')).exists():return
    if not hasattr(state,"http"):state.http=requests.Session()
    url="https://s3.amazonaws.com/images.cocodataset.org/"+kind+"/"+name
    for n in range(4):
        try:
            with state.http.get(url,timeout=(10,24),stream=True) as r:
                r.raise_for_status()
                assert int(r.headers["Content-Length"])<6_000_000
                v=r.content
                assert v[:2]==b"\xff\xd8" and len(v)==int(r.headers["Content-Length"])
            break
        except (requests.RequestException,AssertionError,KeyError):
            if n==3:return 1
            time.sleep(1+n)
    with lock:
        total+=len(v)
        if total>1_800_000_000 or shutil.disk_usage(head).free<55_000_000_000:
            raise OSError("early cache limit")
    tmp=out.with_suffix(".part")
    tmp.write_bytes(v)
    tmp.replace(out)
t=time.time()
fail=0
with ThreadPoolExecutor(18) as pool:
    for i,bad in enumerate(pool.map(image,sequence.items())):
        fail+=int(bool(bad))
        if i%64==0:print(i+1,len(sequence),fail,total,round(time.time()-t,1),flush=True)
print("ready",len(sequence),fail,total)
