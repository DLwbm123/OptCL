"""Measure the conditional effect of history at the original A step size."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
out=here/'results'
parent=here.parent/'matrix_instruction_alignment_v335'
sys.path.insert(0,str(here.parent))
from matrix_instruction_alignment_v335.analyze import base,now,read_one,images,image_errors
cfg=json.loads((here/'plan.json').read_text())


def save(name,records):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def main():
    r=json.loads((out/'run-0.json').read_text())
    assert r['job']==cfg['jobs'][0] and r['rule']==cfg['rules'][0] and r['seed']==cfg['seed']
    assert r['trainable']==46637056 and r['total']==7088560128
    first,on,off=r['branches']
    assert all(b["deterministic"]==bool(i) for i,b in enumerate(r["branches"]))
    assert cfg["optimizer"]==dict(condition=True,coefficient=.5,rms=.00035)
    assert on["groups"]==off["groups"]
    assert all(len(v['groups'])==2 for v in r['branches'])
    assert [g['activation'] for g in on["groups"]]==[0.,1.]
    assert .012<on["groups"][1]["minimum"]<on["groups"][1]["maximum"]<.021
    traces=[]
    for j,arm in enumerate(r['branches']):
        assert arm['constrained']==[0,866,0][j] and arm['penalty']==[128,128,0][j]
        assert arm['task']==int(j>0) and len(arm['train'])==64
        assert arm['memory']['matrices']==866 and 0<=arm['memory']['positive']<=866
        for i,v in enumerate(arm['train']):
            assert all(math.isfinite(v[k]) and v[k]>=0 for k in ('ce','norm','aux','seconds'))
            assert v['step']==i+1
            h=i/2 if i<2 else (1+math.cos(math.pi*(i-2)/62))/2
            assert abs(v['rate']-h)<1.e-9
        assert len(arm['eval'])==1+int(j>0)
        for k,v in enumerate(arm['eval']):
            assert v['task']==k and v['stage']==arm['task'] and len(v['bits'])==256
        for kind,item in arm['memory']['motion'].items():
            bound=cfg['optimizer']['rms'] if kind=='adapter' else cfg['optimizer']['rms']*.1
            traces.append(dict(branch=['first','on','off'][j],kind=kind,
                               first8=statistics.mean(v['ce'] for v in arm['train'][:8]),
                               last8=statistics.mean(v['ce'] for v in arm['train'][-8:]),
                               **item,nominal=bound,ratio=item['rms_per_unit_rate']/bound,
                               **arm["groups"][int(kind=="projector")]))
    for i in (0,1):
        for key in ['norm','ce','aux']:
            x,y=[z['train'][i][key] for z in [on,off]]
            assert math.isclose(x,y,rel_tol=.001,abs_tol=1.e-5)
    all_scores=[]
    by={}
    swapped=[]
    for row,arm in [('on',on),('off',off)]:
        a,b,c=first['eval']+arm['eval']
        by[row]=[a,b,c]
        switched=base.pair(a['bits'],b['bits'])
        x,y,z=(v['accuracy'] for v in [a,b,c])
        all_scores.append(dict(rule=row,learned=x,old=y,last=z,ap=(y+z)/2,drop=x-y,
                               acquisition=(x+z)/2,lost=switched['only_left'],gained=switched['only_right']))
        checks=images(dict(rule=row,evaluation=by[row]))
        swapped.extend(checks if row=='on' else checks[1:])
    for rule in ("history","reference"):
        result,d,_=read_one(now,rule)
        assert r['loaded_norms']==d['loaded_norms']
        assert abs(first['train'][0]['ce']-d['tasks'][0]['train'][0]['ce'])<1.e-4
        by[rule]=d['evaluation']
        all_scores.append({k:result[k] for k in all_scores[0]})
    # Same seed replay of the full fixed arm. Count divergence, never pool the repeats.
    replication=[]
    for stage,v,w in zip(('first','old','last'),by['on'],by['history'],strict=True):
        paired=base.pair(v['bits'],w['bits'])
        replication.append(dict(stage=stage,changed=paired['only_left']+paired['only_right'],**paired))
    save("reproduction",replication)
    contrasts=[]
    for name in ('off','history','reference'):
        contrasts.extend(image_errors('on',name,by['on'],by[name]))
    d={v['metric']:v['paired_change'] for v in contrasts if v['right']=='off'}
    assert d['learned']==0 and abs(d['drop']+d['old'])<1.e-8
    gate=first['eval'][0]['correct']>=26
    record=dict(first_correct=first['eval'][0]['correct'],sufficient_initial_hits=gate,
                practical_retention=gate and d['old']>=1 and d['last']>=-1 and d['ap']>0,
                history_minus_disabled=d)
    (out/'decision.json').write_text(json.dumps(record,indent=2)+'\n')
    save('training',traces)
    save('scores',all_scores)
    save('contrasts',contrasts)
    save('counterfactual',swapped)
    a=first['eval'][0]['bits']
    b,c=on['eval'][0]['bits'],off['eval'][0]['bits']
    summary=[]
    for correct,tag in [('1','initial_hit'),('0','initial_miss')]:
        idx=[i for i,z in enumerate(a) if z==correct]
        pair=base.pair(''.join(b[i] for i in idx),''.join(c[i] for i in idx))
        summary.append(dict(group=tag,n=len(idx),**pair))
    assert sum(x['n'] for x in summary)==256
    assert sum(x['only_left']-x['only_right'] for x in summary)==b.count('1')-c.count('1')
    save('paired_by_first_answer',summary)
    final_pairs=[]
    for tag in ('off','history','reference'):
        for stage,v,w in zip(('first','old','last'),by['on'],by[tag],strict=True):
            final_pairs.append(dict(left='on',right=tag,checkpoint=stage,**base.pair(v["bits"],w["bits"])))
    save('paired_questions',final_pairs)
    print(record)


if __name__=='__main__':
    main()
