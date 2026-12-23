"""Audit the common prefix, unpadded last batch and identical evaluation ordering."""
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
old=json.loads((here.parent/"matrix_instruction_retention_v341"/"plan.json").read_text())
evaluation=json.loads((earlier/"plan.json").read_text())


def validate():
    allowed={"version","jobs","rules","seed","source_run","training","planned_bytes","max_seconds"}
    assert all(cfg[k]==v for k,v in old.items() if k not in allowed)
    assert cfg["seed"]==44 and cfg["evaluation_seed"]==evaluation["seed"]==42
    assert cfg["source_run"]==341 and cfg["rules"]==old["rules"][::-1]
    assert cfg["training"]==[8192,13460] and cfg["branches"]==[2048,13460]
    assert cfg["full"]==[6265,702] and cfg["devices"]==[7,7]
    assert cfg["frozen"] and cfg["batch"]==32 and __debug__


def groups(base,k):
    batches,_=build(cfg,base,k)
    _,subset=build(evaluation,base,k)
    tail=remainder(cfg,base,k,subset)
    n=cfg["training"][k]
    assert len(batches)==(n+31)//32
    assert all(list(map(len,pair))==[16,16] for pair in batches[:-1])
    assert list(map(len,batches[-1]))==([16,16] if not k else [10,10])
    if k:
        small,_=build(dict(cfg,training=old['training']),base,k)
        assert batches[:64]==small and len(small)==64
    return batches,(subset,tail)


def check():
    validate()
    from inputs import Processor,encode
    base=Path(os.environ.get("ASSETS",prev/"assets")).resolve()
    tok=Processor(base,Path(os.environ["CLIP_DIR"]),cfg).tokenizer
    original=json.loads((earlier/"results"/"sample.json").read_text())
    lookup={}
    sets=[]
    rows=[]
    files=set()

    def image(x):
        return int(Path(x['image']).stem.rsplit('_',1)[-1])

    for k,task in enumerate(cfg["tasks"]):
        batches,(a,b)=groups(base,k)
        pool=json.loads((base/'qa'/('train_q_'+task+'.json')).read_text())
        assert len(pool)==[76981,13460][k]
        train=[r for pair in batches for half in pair for r in half]
        assert len(train)==cfg["training"][k]==len(set(map(image,train)))
        test=a+b
        ids=[lookup.setdefault(image(t),len(lookup)) for t in test]
        assert ids==original['tasks'][k]['groups']
        assert len(set(t['question_id'] for t in test))==len(test)==cfg['full'][k]
        files.update(t["image"] for t in train+test)
        sets.append(set(map(image,train)))
        if k:
            assert set(map(image,pool))==sets[-1]
            sets.append(set(map(image,train[:2048])))
        clipped=ignored=tokens=largest=0
        for pair in batches:
            for half in pair:
                active=0
                for record in half:
                    ids,labels,_=encode(tok,record,True,100000)
                    largest=max(largest,len(ids))
                    clipped+=int(len(ids)>cfg["length"])
                    n=sum(z!=-100 for z in labels[1:cfg["length"]])
                    ignored+=int(n==0)
                    active+=n
                assert active>0
                tokens+=active
        assert ignored==0
        rows.append(dict(task=task,train=len(train),length=len(pool),test=len(test),
                         steps=len(batches),last_halves=list(map(len,batches[-1])),
                         clipped=clipped,ignored=ignored,max_length=largest,tokens=tokens))
        print("counts",rows[-1],flush=True)
    used=sets[0]|sets[1]
    assert len(lookup)==3596 and used.isdisjoint(lookup)
    assert all(Path(p).parent.name in ('train2014','val2014') for p in files)
    for kind in ('train2014','val2014'):
        with zipfile.ZipFile(base/(kind+'.zip')) as z:
            assert all(kind+'/'+Path(p).name in z.NameToInfo for p in files if Path(p).parent.name==kind)
    result=dict(tasks=rows,train_images=len(used),test_images=len(lookup),train_test=0,
                overlap_long=len(sets[0]&sets[1]),overlap_short=len(sets[0]&sets[2]),
                short_is_prefix=True,same_evaluation_order=True)
    (here/'results'/'sample.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=="__main__":
    check()
