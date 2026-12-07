"""Merge the two disjoint seed shards into a new results directory."""
import gzip
import json
import os
import shutil
from pathlib import Path


def collect(output, setup_files):
    root=Path.cwd()
    if (root/'exit.txt').read_text().strip()!='0':
        raise SystemExit('Both shards must complete')
    output.mkdir()
    for name in setup_files:
        shutil.copyfile(root/'setup'/name,output/name)
    for name,opener in [('evaluation.csv',open),('curves.csv.gz',gzip.open)]:
        options={'compresslevel':2} if opener is gzip.open else {}
        with opener(output/name,'xt',newline='',**options) as dest:
            header=None
            for part in ('part0','part1'):
                with opener(root/part/name,'rt',newline='') as src:
                    first=src.readline()
                    if header is None:
                        dest.write(first)
                        header=first
                    elif header!=first:
                        raise ValueError('Mismatched headers')
                    shutil.copyfileobj(src,dest)


if __name__=='__main__':
    from summarize import summarize
    output=Path('results')
    collect(output,('selection.json','reuse.csv'))
    metadata=[json.loads((Path(p)/'runtime.json').read_text()) for p in ('part0','part1')]
    (output/'runtime.json').write_text(json.dumps(dict(shards=metadata,physical_devices=[6,7],seed_split='even/odd'),indent=2)+'\n')
    os.chdir(output)
    summarize()
