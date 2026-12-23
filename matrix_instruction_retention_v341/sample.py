"""Repeat the locked task order with another training seed. No answer texts logged."""
import json
import os
from pathlib import Path
import sys
import zipfile

here=Path(__file__).resolve().parent
prev=here.parent/"matrix_instruction_pair_v331"
earlier=here.parent/"matrix_instruction_coverage_v337"
sys.path[:0]=[str(here.parent),str(prev)]
from matrix_instruction_coverage_v337.sample import remainder
from stream import build

cfg=json.loads((here/"plan.json").read_text())
old=json.loads((earlier/"plan.json").read_text())


def validate():
    allowed={"version","jobs","rules","seed","source_run","max_seconds","planned_bytes"}
    assert all(cfg[k]==v for k,v in old.items() if k not in allowed)
    assert cfg["seed"]==43 and cfg["evaluation_seed"]==old["seed"]==42
    assert cfg["source_run"]==337 and cfg["rules"]==old["rules"][::-1]
    assert cfg["training"]==[8192,2048] and cfg["full"]==[6265,702]


def groups(base,k):
    batches,_=build(cfg,base,k)
    _,subset=build(old,base,k)
    return batches,subset,remainder(cfg,base,k,subset)


def check():
    validate()
    from inputs import Processor,encode
    base=Path(os.environ.get("ASSETS",prev/"assets")).resolve()
    tok=Processor(base,Path(os.environ["CLIP_DIR"]),cfg).tokenizer
    original=json.loads((earlier/"results"/"sample.json").read_text())
    lookup={}
    used=set()
    seen=[]
    files=set()
    rows=[]
    def image(x):
        return int(Path(x['image']).stem.rsplit('_',1)[-1])
    for k,task in enumerate(cfg["tasks"]):
        batches,a,b=groups(base,k)
        first,_=build(old,base,k)
        train=[r for pair in batches for half in pair for r in half]
        train42=[r for pair in first for half in pair for r in half]
        assert train[0]!=train42[0] and len(train)==cfg["training"][k]
        test=a+b
        ids=[lookup.setdefault(image(t),len(lookup)) for t in test]
        assert ids==original['tasks'][k]['groups']
        assert len(set(t["question_id"] for t in test))==len(test)==cfg["full"][k]
        files.update(t['image'] for t in train+test)
        imgs=set(map(image,train))
        seen.append(imgs)
        used.update(imgs)
        clipped=ignored=tokens=0
        largest=0
        for pair in batches:
            for half in pair:
                active=0
                assert len(half)==16
                for t in half:
                    ids,labels,_=encode(tok,t,True,100000)
                    largest=max(largest,len(ids))
                    clipped+=int(len(ids)>cfg["length"])
                    n=sum(x!=-100 for x in labels[1:cfg["length"]])
                    ignored+=int(n==0)
                    active+=n
                assert active>0
                tokens+=active
        rows.append(dict(task=task,train=len(train),unique=len(imgs),
                         in_seed42=len(imgs.intersection(map(image,train42))),test=len(test),
                         clipped=clipped,ignored=ignored,max_length=largest,tokens=tokens))
        print("counts",rows[-1],flush=True)
    assert len(lookup)==3596 and used.isdisjoint(lookup)
    for kind in ('train2014','val2014'):
        with zipfile.ZipFile(base/(kind+'.zip')) as z:
            assert all(kind+'/'+Path(p).name in z.NameToInfo for p in files if Path(p).parent.name==kind)
    result=dict(tasks=rows,test_images=len(lookup),train_images=len(used),train_test=0,
                train_shared=len(seen[0].intersection(seen[1])),same_evaluation_order=True)
    (here/'results'/'sample.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    check()
