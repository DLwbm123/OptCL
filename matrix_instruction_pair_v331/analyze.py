"""Recompute the locked VQA pairing from training traces and hit indicators only."""
import csv, json, math, statistics
from collections import Counter
from pathlib import Path

here=Path(__file__).resolve().parent
out=here/"results"
cfg=json.loads((here/"plan.json").read_text())
def save(name,rows):
    with (out/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})

def read(i):
    r=json.loads((out/f"run-{i}.json").read_text())
    assert r['job']==cfg['jobs'][i] and r['seed']==cfg['seed'] and r['rule']==cfg['rules'][i]
    assert r['trainable']==46_637_056 and r['total']==7_088_560_128
    assert len(r["tasks"])==len(cfg['tasks'])==2
    assert [(t['stage'],t['task']) for t in r["evaluation"]]==[(0,0),(1,0),(1,1)]
    trace=[]
    for k,t in enumerate(r['tasks']):
        n=math.ceil(cfg["training"][k]/cfg["batch"])
        assert t['task']==k and len(t['train'])==n
        warm=math.ceil(cfg['warmup']*n)
        for j,step in enumerate(t["train"]):
            ratio=(j/max(1,warm) if j<warm else .5*(1+math.cos(math.pi*(j-warm)/max(1,n-warm))))
            assert step["step"]==j+1 and abs(step["rate"]-ratio)<1e-10
            assert all(math.isfinite(step[a]) and step[a]>=0 for a in ['ce','norm','aux','seconds'])
        if r["rule"]=="reference":
            assert t["memory"]["codebooks"]==10 and t["memory"]["frozen"]==26*(k+1)
        if r["rule"]=="history":assert t["memory"]["matrices"]==866
        steps=t["train"]
        trace.append(dict(arm=r["rule"],task=cfg["tasks"][k],steps=n,
            mean_ce_first8=statistics.mean(z["ce"] for z in steps[:8]),
            mean_ce_last8=statistics.mean(z["ce"] for z in steps[-8:]),
            mean_ce=statistics.mean(z["ce"] for z in steps),
            aux=statistics.mean(z["aux"] for z in steps),
            clipped=sum(z["norm"]>cfg['grad_clip'] for z in steps),
            median_step_seconds=statistics.median(z["seconds"] for z in steps),
            train_seconds=sum(z["seconds"] for z in steps)))
    for v in r['evaluation']:
        assert v['n']==cfg["evaluation"][v["task"]]==len(v['bits'])
        assert set(v['bits'])<=set("01") and v['correct']==v['bits'].count("1")
        assert abs(v['accuracy']-100*v['correct']/v['n'])<1e-8
    return r,trace

def pair(a,b):
    assert len(a)==len(b)
    c=Counter(zip(a,b))
    return {'both':c['1','1'],'only_left':c['1','0'],'only_right':c['0','1'],
            'neither':c['0','0'],'left_minus_right_pp':100*(c['1','0']-c['0','1'])/len(a)}

def summarize():
    rows,matched,trace=[],[],[]
    records=[]
    for i,_ in enumerate(cfg["rules"]):
        r,z=read(i)
        records.append(r)
        trace.extend(z)
        init,old,new=r['evaluation']
        scores=[v['accuracy'] for v in r['evaluation']]
        first,final,last=scores
        changes=pair(init["bits"],old["bits"])
        rows.append(dict(arm=r["rule"],learned=first,old=final,last=last,
            ap=(final+last)/2,drop=first-final,acquisition=(first+last)/2,
            lost=changes["only_left"],gained=changes["only_right"],
            cap_hits=sum(v["at_limit"] for v in r["evaluation"]),
            seconds=r["seconds"],peak_allocated_gib=r["peak_allocated"]/2**30))
    a,b=records
    for z in ['ce','aux','norm']:
        x,y=[r["tasks"][0]["train"][0][z] for r in records]
        print("first",z,x,y)
    for label,x,y in zip(("T1_after_T1","T1_after_T2","T2_after_T2"),a["evaluation"],b["evaluation"]):
        matched.append(dict(question_set=label,left=a['rule'],right=b['rule'],**pair(x["bits"],y["bits"])))
    contrast={k:rows[0][k]-rows[1][k] for k in ('learned','old','last','ap','drop','acquisition')}
    assert abs(contrast["ap"]-contrast["acquisition"]+.5*contrast["drop"])<1e-7
    save("scores.csv",rows)
    save("contrasts.csv",[contrast])
    save("training.csv",trace)
    save("paired_questions.csv",matched)
    from precision import image_errors
    p=image_errors(a['rule'],b['rule'],a['evaluation'],b['evaluation'])
    assert all(abs(contrast[r["metric"]]-r["paired_change"])<1e-7 for r in p)
    save("image_se.csv",p)
    print("scores",rows)
    print("delta",contrast)
    print("paired",matched)

if __name__=="__main__":summarize()
