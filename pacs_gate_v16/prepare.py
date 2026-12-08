"""Prepare paired image-id splits and a shared resized uint8 cache on the data volume."""
import csv
import io
import shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

cache=Path('cache')
source=next(p for p in (cache/'source.parquet',cache/'images.parquet') if p.is_file() and p.stat().st_size==191395900)
snapshot=cache/'snapshot.parquet'
shutil.copyfile(source,snapshot)
table=pq.ParquetFile(snapshot)
meta=table.read(columns=['domain','label']).to_pydict()
domains=np.array(meta['domain']); labels=np.array(meta['label'])
assert len(labels)==9991 and set(labels)==set(range(7))
rng=np.random.default_rng(528136)
split=np.empty(len(labels),dtype='U8')
for domain in sorted(set(domains)):
    for label in range(7):
        ids=rng.permutation(np.where((domains==domain)&(labels==label))[0])
        n=len(ids)
        a,b,c=round(.64*n),round(.72*n),round(.8*n)
        for name,part in zip(('train','cal','decision','test'),np.split(ids,[a,b,c])):
            split[part]=name
with open('results/split.csv','w') as f:
    w=csv.writer(f); w.writerow(['row_id','domain','label','partition'])
    w.writerows(zip(range(len(labels)),domains,labels,split))
# Selecting partitions below is enforced in the training loader. Resize is label independent.
output=np.lib.format.open_memmap(cache/'pixels.tmp',mode='w+',dtype='uint8',shape=(len(labels),224,224,3))
i=0
for batch in table.iter_batches(batch_size=32,columns=['image']):
    for item in batch.column(0).to_pylist():
        with Image.open(io.BytesIO(item['bytes'])) as image:
            output[i]=np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        i+=1
assert i==len(labels)
output.flush()
(cache/'pixels.tmp').replace(cache/'pixels.npy')
print(dict(zip(*np.unique(domains,return_counts=True))))
