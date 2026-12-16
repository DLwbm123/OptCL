"""Validate the pre-existing image cache and recover ImageFolder's within-domain order."""
from pathlib import Path
from collections import defaultdict
import json
import io
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

source=pq.ParquetFile("data/rows.parquet")
labels=json.loads(source.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
assert labels==['dog','elephant','giraffe','guitar','horse','house','person']
x=np.load("data/pixels.npy",mmap_mode="r")
assert x.shape==(9991,224,224,3) and x.dtype==np.uint8
rows=defaultdict(list)
i=0
for batch in source.iter_batches(batch_size=64):
    for row in batch.to_pylist():
        d,c,name=row["domain"],row["label"],row["image"]["path"]
        assert Path(name).name==name and Path(name).suffix.lower() in (".jpg",".jpeg",".png")
        if not rows[d,c]:
            with Image.open(io.BytesIO(row["image"]["bytes"])) as img:
                assert np.array_equal(x[i],np.asarray(img.convert("RGB").resize((224,224),Image.Resampling.BILINEAR)))
        rows[d,c].append((name,i))
        i+=1
assert i==9991 and len(rows)==28
index={}
for d in sorted({key[0] for key in rows}):
    index[d]=[]
    (Path("data/PACS")/d).mkdir(parents=True,exist_ok=True)
    for j in range(7):
        r=rows[d,j]
        assert r and len(set(n for n,_ in r))==len(r)
        index[d].extend([(i,j) for name,i in sorted(r)])
assert sorted(i for v in index.values() for i,j in v)==list(range(9991))
Path("data/index.json").write_text(json.dumps(dict(index=index,labels=labels)))
print({d:len(r) for d,r in index.items()})
