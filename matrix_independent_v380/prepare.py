"""Read only Office-Home image members. No archive directories or scripts are extracted."""
import io
import json
import os
from pathlib import Path, PurePosixPath
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image
from check import here,validate,prerequisite,load

root=here/"data"


def inventory(z,plan):
    aliases={s.lower().replace(" ",""):s for s in plan["domains"]}
    groups={d:defaultdict(list) for d in plan["domains"]}
    seen=set()
    for f in z.infolist():
        parts=PurePosixPath(f.filename).parts
        if f.is_dir() or "__MACOSX" in parts or any(p.startswith(".") for p in parts):
            continue
        if PurePosixPath(f.filename).suffix.lower() not in (".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"):
            continue
        assert len(parts)>=3 and f.file_size<=50_000_000
        d,c,n=parts[-3:]
        domain=aliases[d.lower().replace("_","").replace(" ","").replace("-","")]
        assert (domain,c,n) not in seen
        seen.add((domain,c,n))
        groups[domain][c].append((n,f))
    labels=sorted(groups[plan["domains"][0]])
    print("inventory",len(seen),[(s,len(groups[s]),sum(map(len,groups[s].values()))) for s in groups],flush=True)
    assert 15000<=len(seen)<=16000
    assert len(labels)==65 and all(sorted(g)==labels for g in groups.values())
    return groups,labels,len(seen)


def prepare():
    plan=validate()
    prerequisite()
    src=root/"source.zip"
    assert src.stat().st_size==plan["archive_bytes"]
    dest,idx=root/"pixels.npy",root/"index.json"
    if idx.exists():
        book=load(idx)
        n=sum(len(v) for v in book["index"].values())
        assert 15000<=n<=16000 and len(book["labels"])==65
        x=np.load(dest,mmap_mode="r",allow_pickle=False)
        assert x.shape==(n,224,224,3) and x.dtype==np.uint8
        return
    with zipfile.ZipFile(src) as z:
        groups,labels,total=inventory(z,plan)
        cache=root/"pixels.partial"
        pixels=np.lib.format.open_memmap(cache,mode="w+",dtype=np.uint8,shape=(total,224,224,3))
        index={}
        i=0
        for d,g in groups.items():
            (root/"PACS"/d).mkdir(parents=True,exist_ok=True)
            idxs=index[d]=[]
            for y,c in enumerate(labels):
                for name,member in sorted(g[c]):
                    with Image.open(io.BytesIO(z.read(member))) as im:
                        assert im.width*im.height<=60_000_000
                        pixels[i]=np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR))
                    idxs.append([i,y])
                    i+=1
            print("prepared",len(index),len(idxs),i,flush=True)
        assert i==total
        pixels.flush()
        del pixels
        cache.replace(dest)
        tmp=root/"index.partial"
        tmp.write_text(json.dumps(dict(index=index,labels=labels)))
        tmp.replace(idx)
    print("ready",i,dest.stat().st_size,flush=True)


if __name__=="__main__":
    prepare()
