"""Stream the two original datasets in place. No extracted duplicate archives."""
import concurrent.futures as cf
from pathlib import Path
import json, os, re, shutil, time, urllib.request as req

base = Path("assets")
def size_guard():
    if shutil.disk_usage(base).free < 55_000_000_000:
        raise OSError("disk margin")
    if sum(p.stat().st_blocks*512 for p in base.glob("**/*") if p.is_file()) >= 38_000_000_000:
        raise OSError("asset budget")

def stream(url, name, nbytes, workers):
    size_guard()
    assert "/" not in name and 0 < nbytes <= 14_000_000_000
    path = base/name
    if path.exists():
        assert path.stat().st_size == nbytes
        return
    part = path.with_suffix(path.suffix + ".part")
    state = base/(name+".ranges")
    seg = 24*1024**2
    done = set(map(int,state.read_text().split())) if part.exists() and state.exists() else set()
    t = time.monotonic()
    def piece(i):
        s = i*seg
        end = min(nbytes,s+seg)-1
        for trial in range(7):
            try:
                message = req.Request(url,headers={"Range":f"bytes={s}-{end}"})
                with req.urlopen(message, timeout=50) as r:
                    if r.status == 206:
                        assert r.headers.get("Content-Range")==f"bytes {s}-{end}/{nbytes}"
                    else:
                        assert s == 0 and end+1 == nbytes and r.status == 200
                    read = r.read(end-s+2)
                    assert len(read) == end-s+1
                    assert os.pwrite(fd,read,s) == len(read)
                return i
            except Exception as e:
                print("retry", name, i, trial, type(e).__name__,str(e)[:75],flush=True)
                if trial==6: raise
                time.sleep(min(12,2**trial))
    fd = os.open(part,os.O_RDWR|os.O_CREAT,0o600)
    try:
        with cf.ThreadPoolExecutor(workers) as pool, state.open("a") as log:
            todo = [i for i in range((nbytes+seg-1)//seg) if i not in done]
            jobs = [pool.submit(piece,i) for i in todo]
            try:
                for j,job in enumerate(cf.as_completed(jobs)):
                    i=job.result()
                    print(i,file=log,flush=True)
                    if j % 12 == 0:
                        size_guard()
                        print(name,j+1,len(todo),round(time.monotonic()-t,1),flush=True)
            except BaseException:
                for job in jobs: job.cancel()
                raise
    finally:
        os.close(fd)
    assert part.stat().st_size == nbytes
    part.replace(path)
    print("ready",name,nbytes,flush=True)

def model():
    root = "https://www.modelscope.cn/api/v1/models/lmsys/vicuna-7b-v1.5/repo"
    table = json.load(req.urlopen(root+"/files?Revision=master&Recursive=true",timeout=30))["Data"]["Files"]
    keys = {"config.json","generation_config.json","pytorch_model.bin.index.json",
        "pytorch_model-00001-of-00002.bin","pytorch_model-00002-of-00002.bin",
        "tokenizer.model","tokenizer_config.json","special_tokens_map.json"}
    items = [(x['Path'],x["Size"]) for x in table if x["Path"] in keys]
    assert len(items)==len(keys) and sum(sz for _,sz in items)<13_500_000_000
    for name,size in sorted(items,key=lambda z:z[1]):
        stream(root+"?Revision=master&FilePath="+name,name,size,6)

def coco(kind):
    name=kind+"2014.zip"
    url="https://s3.amazonaws.com/images.cocodataset.org/zips/"+name
    with req.urlopen(req.Request(url,headers={"Range":"bytes=0-1"}),timeout=40) as r:
        length=int(r.headers["Content-Range"].split("/")[-1])
    assert length <= (13_600_000_000 if kind=="train" else 7_000_000_000)
    stream(url,name,length,6)

if __name__=="__main__":
    with cf.ThreadPoolExecutor(3) as pool:
        calls = [pool.submit(model),pool.submit(coco,"train"),pool.submit(coco,"val")]
        for call in cf.as_completed(calls):call.result()
