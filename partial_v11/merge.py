"""Merge the two disjoint seed shards into a new results directory."""
import os
import gzip
import json
import shutil
from pathlib import Path

from summarize import summarize

root=Path.cwd()
output=root/'results'
paths=[root/'part0',root/'part1']
if (root/'exit.txt').read_text().strip()!='0':
    raise SystemExit('Both shards must complete')
output.mkdir()
for name in ('selection.json','reuse.csv'):
    shutil.copyfile(root/'setup'/name,output/name)
metadata=[json.loads((p/'runtime.json').read_text()) for p in paths]
(output/'runtime.json').write_text(json.dumps(dict(shards=metadata,physical_devices=[6,7],seed_split='even/odd'),indent=2)+'\n')
for name,opener in [('evaluation.csv',open),('curves.csv.gz',gzip.open)]:
    options={'compresslevel':2} if opener is gzip.open else {}
    with opener(output/name,'xt',newline='',**options) as dest:
        header=None
        for path in paths:
            with opener(path/name,'rt',newline='') as src:
                first=src.readline()
                if header is None:
                    dest.write(first)
                    header=first
                elif header!=first:
                    raise ValueError('Mismatched headers')
                shutil.copyfileobj(src,dest)
os.chdir(output)
summarize()
