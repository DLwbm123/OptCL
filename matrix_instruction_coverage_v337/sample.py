"""Evaluate each question exactly once at the final stage. Expose only group numbers."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import zipfile

here=Path(__file__).resolve().parent
prev=here.parent/"matrix_instruction_pair_v331"
sys.path.insert(0,str(prev))
from stream import build


def remainder(cfg,base,k,subset):
    path=base/'qa'/('test_q_'+cfg["tasks"][k]+'.json')
    full=json.loads(path.read_text())
    lookup={r["question_id"]:r for r in full}
    assert len(lookup)==len(full)==cfg["full"][k]
    ids={r["question_id"] for r in subset}
    assert len(subset)==len(ids)==cfg['evaluation'][k]
    assert all(lookup[r['question_id']]==r for r in subset)
    return [r for r in full if r['question_id'] not in ids]


def groups(cfg,base):
    orig=json.loads((prev/'plan.json').read_text())
    key={}
    checks=[]
    trainsets=[]
    known=set()
    all_paths=set()
    def im(row):
        return int(Path(row['image']).stem.rsplit('_',1)[-1])
    for k,task in enumerate(cfg["tasks"]):
        batches,subset=build(cfg,base,k)
        previous,used=build(orig,base,k)
        assert previous==batches[:len(previous)] and subset==used
        examples=[r for pair in batches for half in pair for r in half]
        trainsets.append(set(map(im,examples)))
        assert len(examples)==cfg['training'][k]
        tests=subset+remainder(cfg,base,k,subset)
        all_paths.update(r['image'] for r in examples+tests)
        lookup=[key.setdefault(im(r),len(key)) for r in tests]
        known.update(lookup[:len(subset)])
        checks.append(dict(task=task,train=len(examples),train_images=len(trainsets[-1]),test=len(tests),
                           test_images=len(set(lookup)),groups=lookup))
    for row in checks:
        row['new_image_questions']=sum(group not in known for group in row['groups'])
    assert not set(key).intersection(set.union(*trainsets))
    for kind in ("train2014","val2014"):
        with zipfile.ZipFile(base/(kind+".zip")) as z:
            required={kind+'/'+Path(path).name for path in all_paths if Path(path).parent.name==kind}
            assert required.issubset(z.NameToInfo)
    return dict(tasks=checks,test_images=len(key),original_test_images=len(known),
                train_intersection=len(set.intersection(*trainsets)),train_test=0)


if __name__=="__main__":
    cfg=json.loads((here/'plan.json').read_text())
    base=Path(os.environ.get('ASSETS',prev/'assets')).resolve()
    report=groups(cfg,base)
    (here/'results'/'sample.json').write_text(json.dumps(report)+'\n')
    print({k:v for k,v in report.items() if k!='tasks'})
    for d in report['tasks']:
        print({k:v for k,v in d.items() if k!='groups'})
