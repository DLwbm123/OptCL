"""Descriptive paired effects of the two position schedules on identical questions."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_instruction_coverage_v337.analyze import order,reader,base
lib=reader(here)
cfg=lib.cfg
arms=cfg["rules"]
assert arms==["history","reference"] and cfg["seed"]==44
assert cfg["branches"]==[2048,13460]
save=lib.save


def evaluate(cases, slopes, weights):
    # Combine all paired terms before clustering residuals. Both tasks can share an image.
    by=defaultdict(float)
    total=0.
    for j,idx in enumerate((order[0],order[0],order[1])):
        if not weights[j]:
            continue
        values=[100*sum(v*int(z) for v,z in zip(slopes,a,strict=True))
                for a in zip(*(x[j] for x in cases),strict=True)]
        count=len(values)
        effect=sum(values)/count
        total+=effect*weights[j]
        for im,val in zip(idx,values,strict=True):
            by[im]+=weights[j]*(val-effect)/count
    assert abs(sum(by.values()))<1.e-7
    m=len(by)
    assert m>1
    se=math.sqrt(m/(m-1)*sum(t*t for t in by.values()))
    return dict(images=m,delta=total,conditional_se=se,lo=total-1.96*se,hi=total+1.96*se)


def read(i,training,motion,generation):
    row=json.loads((lib.out/f"run-{i}.json").read_text())
    rule=arms[i]
    assert row["rule"]==rule and row["job"]==cfg["jobs"][i] and row["seed"]==44
    assert row["total"]==7_088_560_128 and row["trainable"]==46_637_056
    assert len(row['branches'])==3
    sets=[]
    for j,arm in enumerate(row['branches']):
        k=int(j>0)
        assert arm['task']==k and arm['n']==[8192,2048,13460][j]
        assert not k or arm['deterministic']
        steps=arm['train']
        n=math.ceil(arm['n']/cfg["batch"])
        assert n==len(steps)==[256,64,421][j]
        warm=math.ceil(n*cfg["warmup"])
        for t,step in enumerate(steps):
            expected=t/warm if t<warm else .5*(1+math.cos(math.pi*(t-warm)/(n-warm)))
            assert step["step"]==t+1 and abs(expected-step["rate"])<1.e-10
            assert all(math.isfinite(step[x]) and step[x]>=0 for x in ("ce","norm","aux","seconds"))
        assert abs(sum(z["rate"] for z in steps)-n/2)<1.e-8
        stats=arm["memory"]
        if i==0:
            assert stats["matrices"]==866
        else:
            assert stats['frozen']==26*(k+1) and stats["codebooks"]==10
        common=dict(rule=rule,task=cfg["tasks"][k],steps=n)
        training.append(dict(**common,dialogs=arm["n"],warm=warm,mean_ce=mean(z["ce"] for z in steps),
            early_ce=mean(z["ce"] for z in steps[:8]),end_ce=mean(z["ce"] for z in steps[-8:]),
            aux=mean(z["aux"] for z in steps),clipped=sum(z["norm"]>cfg["grad_clip"] for z in steps),
            median_seconds=median(z["seconds"] for z in steps),seconds=sum(z["seconds"] for z in steps)))
        for key,val in stats['motion'].items():
            assert math.isfinite(val['step_energy']) and val["step_energy"]>0
            motion.append(dict(**common,block=key,**{h:format(v,'.12g') if isinstance(v,float) else v for h,v in val.items()}))
        scores=[]
        for item,(a,b) in enumerate(zip(arm['evaluation'],arm['extra'],strict=True)):
            for v in (a,b):
                assert v['stage']==k and v['task']==item
                assert v['n']==len(v['bits']) and not set(v['bits'])-set("01")
                assert v['correct']==v['bits'].count('1') and abs(v["accuracy"]-100*v["correct"]/v["n"])<1.e-8
            value=a['bits']+b['bits']
            assert a['n']==256 and len(value)==cfg['full'][item]
            generation.append(dict(**common,measure=cfg["tasks"][item],questions=len(value),correct=value.count("1"),
                mean_tokens=sum(v['n']*v['mean_tokens'] for v in (a,b))/len(value),
                at_limit=a['at_limit']+b['at_limit'],seconds=a["seconds"]+b["seconds"]))
            scores.append(value)
        assert len(scores)==1+k
        sets.append(scores)
    for t in (0,1):
        for key in ('ce','aux','norm'):
            x,y=(z['train'][t][key] for z in row['branches'][1:])
            assert math.isclose(x,y,rel_tol=.001,abs_tol=.00001)
    return row,[sets[0]+extra for extra in sets[1:]]


def main():
    partition=json.loads((lib.out/'sample.json').read_text())
    assert partition['short_is_prefix'] and partition['train_test']==0 and partition['same_evaluation_order']
    training,motion,generation=[],[],[]
    raw,cases=zip(*(read(i,training,motion,generation) for i in [0,1]))
    assert raw[0]['loaded_norms']==raw[1]['loaded_norms']
    for key in ('ce','aux'):
        x,y=[r["branches"][0]["train"][0][key] for r in raw]
        assert abs(x-y)<1.e-4,(key,x,y)
    rows,groups,changes,paired=[],[],[],[]
    labels=[(0,0),(1,0),(0,1),(1,1)]
    all_cases=[cases[i][j] for i,j in labels]
    for (i,j),(initial,final,last) in zip(labels,all_cases,strict=True):
        p=base.pair(initial,final)
        f,r,l=[100*z.count("1")/len(z) for z in (initial,final,last)]
        d=evaluate([[initial,final,last]],[1],(1,-1,0))
        assert abs(f-r-d["delta"])<1.e-8
        rows.append(dict(rule=arms[i],steps=(64,421)[j],first=f,old=r,last=l,ap=(r+l)/2,drop=f-r,
                         se_drop=d["conditional_se"],retained=p['both'],lost=p['only_left'],
                         gained=p['only_right'],still_wrong=p['neither']))
    effects={}
    designs={"short":[1,-1,0,0],"full":[0,0,1,-1],"history_extension":[-1,0,1,0],
             "reference_extension":[0,-1,0,1],"interaction":[-1,1,1,-1]}
    for name,slopes in designs.items():
        for key,w in [('first',(1,0,0)),('old',(0,1,0)),('last',(0,0,1)),('drop',(1,-1,0)),('ap',(0,.5,.5))]:
            result=evaluate(all_cases,slopes,w)
            assert abs(result['delta']-sum(v*t[key] for v,t in zip(slopes,rows,strict=True)))<1.e-8
            effects[name,key]=result['delta']
            changes.append(dict(comparison=name,metric=key,**result))
        assert abs(effects[name,'old']-effects[name,'first']+effects[name,'drop'])<1.e-8
        if name!='interaction':
            a,b=all_cases[slopes.index(1)],all_cases[slopes.index(-1)]
            for key,x,y in zip(('first','old','last'),a,b,strict=True):
                paired.append(dict(comparison=name,metric=key,**base.pair(x,y)))
    common={}
    for j in (0,1):
        (a,b,_),(c,d,_)=cases[0][j],cases[1][j]
        for key in ("11","10","01","00"):
            choose=[t for t,(x,y) in enumerate(zip(a,c,strict=True)) if x+y==key]
            if not choose:
                continue
            g=base.pair(''.join(b[t] for t in choose),''.join(d[t] for t in choose))
            if key=="11":
                common[j]=g['only_left']-g['only_right']
            groups.append(dict(steps=(64,421)[j],first_history=key[0],first_reference=key[1],
                               n=len(choose),final_history=g['both']+g['only_left'],
                               final_reference=g['both']+g['only_right'],**g))
    assert abs(effects['interaction','first'])<1.e-10 and sum(x['steps'] for x in training)==1482
    J=effects["interaction","old"]
    tests=dict(interaction_positive=J>1.e-8,recognition_positive=effects['full','old']>1.e-8,
               retained_more=common[1]>0,location_within_one=effects['full','last']>=-1.00000001,
               mean_positive=effects['full','ap']>1.e-8)
    decision=dict(J=J,short_common=common[0],long_common=common[1],
                  reference_net_loss_full=rows[-1]['drop']>1.e-8,tests=tests,passed=all(tests.values()))
    for key,items in [('scores',rows),('changes',changes),('initial_groups',groups),('paired',paired),
                      ('training',training),('motion',motion),('generation',generation)]:
        save(key+'.csv',items)
    (lib.out/'decision.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    print(decision)


if __name__=='__main__':
    main()
