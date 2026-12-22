"""Recompute paired accuracy and conditional image-cluster errors without a GPU."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_instruction_alignment_v335.analyze import reader,read_one,now,base,image_errors
long=reader(here)
cfg=long.cfg
out=long.out
sample=json.loads((out/"sample.json").read_text())
order=[v["groups"] for v in sample["tasks"]]
seen=set(order[0][:256]+order[1][:256])
assert len(seen)==sample["original_test_images"]==476 and sample["train_test"]==0
assert list(map(len,order))==cfg["full"]


def select(which,group):
    if which=="complete":
        return list(range(len(group)))
    if which=="original":
        return list(range(256))
    if which=="remaining":
        return list(range(256,len(group)))
    assert which=="new_images"
    return [j for j,im in enumerate(group) if im not in seen]


def record(rule):
    row,r,traces=read_one(long,rule)
    short,prior,_=read_one(now,rule)
    assert r["loaded_norms"]==prior["loaded_norms"]
    assert abs(r["tasks"][0]["train"][0]["ce"]-prior["tasks"][0]["train"][0]["ce"])<1e-4
    assert len(r["extra"])==2
    bits=[]
    for k,(a,b) in enumerate(zip(r["evaluation"][1:],r['extra'],strict=True)):
        assert b["stage"]==1 and b["task"]==k and set(b["bits"])<=set("01")
        assert b["n"]==len(b["bits"]) and b["n"]+a["n"]==cfg["full"][k]
        assert b["correct"]==b["bits"].count("1")
        assert abs(b["accuracy"]-100*b["correct"]/b["n"])<1.e-8
        bits.append(a["bits"]+b["bits"])
    return row,r,bits,traces,short,prior


def paired(left,right,which):
    rows=[]
    errors=defaultdict(float)
    for key,a,b,group in zip(cfg['tasks'],left,right,order,strict=True):
        where=select(which,group)
        x=''.join(a[i] for i in where)
        y=''.join(b[i] for i in where)
        n=len(where)
        v=base.pair(x,y)
        residual=defaultdict(float)
        for i in where:
            residual[group[i]]+=(100*(int(a[i])-int(b[i]))-v["left_minus_right_pp"])/n
        assert abs(sum(residual.values()))<1.e-7
        m=len(residual)
        se=math.sqrt(m/(m-1)*sum(s*s for s in residual.values()))
        for im,d in residual.items():
            errors[im]+=.5*d
        rows.append(dict(scope=which,task=key,n=n,images=m,history_hits=x.count("1"),
                         reference_hits=y.count("1"),history=100*x.count("1")/n,
                         reference=100*y.count("1")/n,**v,conditional_image_se=se))
    m=len(errors)
    se=math.sqrt(m/(m-1)*sum(s*s for s in errors.values()))
    avg={key:.5*sum(v[key] for v in rows) for key in ("history","reference","left_minus_right_pp")}
    macro=dict(scope=which,images=m,**avg,conditional_image_se=se)
    return rows,macro


def analyze():
    subset=[]
    bits=[]
    contrasts=[]
    train=[]
    motion=[]
    inputs=[]
    generations=[]
    for rule in cfg['rules']:
        row,r,ans,t,short,prior=record(rule)
        assert row['init']=='pretrained'
        subset.append(row)
        bits.append(ans)
        train.extend(t)
        inputs.append(r['evaluation'])
        for stage,v in zip(("first","old","last","more_old","more_last"),r["evaluation"]+r["extra"],strict=True):
            generations.append(dict(rule=rule,stage=stage,**{k:v[k] for k in ("n","correct","mean_tokens","max_tokens","at_limit","seconds")}))
        for j,v in enumerate(r["tasks"]):
            for name,stats in v["memory"]["motion"].items():
                motion.append(dict(rule=rule,task=j,kind=name,**{k:format(v,'.12g') if isinstance(v,float) else v for k,v in stats.items()}))
        contrasts.extend(image_errors(rule+"_256",rule+"_64",r['evaluation'],prior["evaluation"]))
    contrasts.extend(image_errors(*cfg["rules"],*inputs))
    assert len(contrasts)==18
    rows=[]
    macro=[]
    for scope in ("complete","original","remaining","new_images"):
        details,both=paired(*bits,scope)
        rows.extend(details)
        macro.append(both)
    assert macro[0]["images"]==sample["test_images"]
    assert abs(macro[1]["left_minus_right_pp"]-(subset[0]["ap"]-subset[1]["ap"]))<1.e-7
    assert sum(v['n'] for v in rows if v['scope']=='new_images')==sum(x['new_image_questions'] for x in sample['tasks'])
    for name,data in [("scores",rows),("macro",macro),("original",subset),
                      ("contrasts",contrasts),("training",train),("motion",motion),("generation",generations)]:
        long.save(name+".csv",data)
    print(macro)
    print(subset)


if __name__=="__main__":
    analyze()
