"""Select a held-out development set by image inside the train split only."""
import json
import os
from pathlib import Path
import random
import zipfile
import torch

here=Path(__file__).resolve().parent


def partition(cfg,base):
    reserved=set()
    data=[]
    notes=[]
    for k,task in enumerate(cfg['tasks']):
        train=json.loads((base/'qa'/('train_q_'+task+'.json')).read_text())
        data.append(train)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
        assert cfg["training"][k]<=cfg["exclude_training"][k]
        used={train[i]['image'] for i in order[:cfg['exclude_training'][k]]}
        reserved.update(used)
        notes.append(dict(task=task,rows=len(train),excluded=len(used)))
    selected=set()
    sets=[]
    for k,train in enumerate(data):
        order=list(range(len(train)))
        random.Random(cfg['dev_seed']+k).shuffle(order)
        rows=[]
        for i in order:
            im=train[i]['image']
            if im in reserved or im in selected:continue
            assert Path(im).parent.name in ('train2014','val2014')
            selected.add(im)
            q,a=train[i]['conversations'][:2]
            assert q['from']=='human' and a['from']=='gpt' and q['value'].startswith('<image>\n')
            rows.append(dict(image=im,text=q['value'].replace('<image>','').strip(),answer=a['value']))
            if len(rows)==cfg['dev_count']:break
        assert len(rows)==cfg['dev_count']
        sets.append(rows)
        notes[k]['selected']=len(rows)
    assert not selected.intersection(reserved) and len(selected)==2*cfg['dev_count']
    def image_id(path):
        return int(Path(path).stem.rsplit('_',1)[-1])
    ids={image_id(p) for p in selected}
    assert len(ids)==len(selected) and ids.isdisjoint(map(image_id,reserved))
    for task in cfg["tasks"]:
        test=json.loads((base/'qa'/('test_q_'+task+'.json')).read_text())
        assert ids.isdisjoint(image_id(t['image']) for t in test)
    for kind in ('train2014','val2014'):
        with zipfile.ZipFile(base/(kind+'.zip')) as z:
            assert all(kind+'/'+Path(p).name in z.NameToInfo for p in selected if Path(p).parent.name==kind)
    return sets,dict(tasks=notes,distinct_excluded=len(reserved),distinct_selected=len(selected),overlap=0,official_test_overlap=0)


if __name__=='__main__':
    cfg=json.loads((here/'plan.json').read_text())
    dev,counts=partition(cfg,Path(os.environ["ASSETS"]))
    print(counts)
