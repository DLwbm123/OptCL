"""Complete recognition trajectories and same-image paired effects for one fresh seed."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_instruction_alignment_v335.analyze import reader,read_one,base
from matrix_instruction_coverage_v337 import analyze as prior

new=reader(here)
out=new.out
rules=["history","reference"]
assert new.cfg["seed"]==43 and new.cfg["rules"]==rules[::-1]
assert json.loads((out/"sample.json").read_text())["same_evaluation_order"]


def read(rule):
    row,r,train=read_one(new,rule)
    assert len(r["extra"])==2
    complete=[]
    lengths=[]
    for part,(x,y) in enumerate(zip(r["evaluation"],[r["first_extra"],*r["extra"]],strict=True)):
        for item in (x,y):
            assert item["n"]==len(item["bits"]) and set(item["bits"])<=set("01")
            assert item["correct"]==item["bits"].count("1") and abs(100*item["correct"]/item["n"]-item["accuracy"])<1.e-8
            assert (item["stage"],item["task"])==[(0,0),(1,0),(1,1)][part]
        bits=x["bits"]+y["bits"]
        assert len(bits)==new.cfg["full"][x["task"]]
        complete.append(bits)
        lengths.append(dict(rule=rule,measure=["first","old","last"][part],questions=len(bits),
                            correct=bits.count("1"),mean_tokens=sum(z["mean_tokens"]*z["n"] for z in (x,y))/len(bits),
                            max_tokens=max(x["max_tokens"],y["max_tokens"]),at_limit=x["at_limit"]+y["at_limit"]))
    return row,r,complete,train,lengths


def scores(rule,measurements,seed,scope):
    a,b,c=measurements
    first,old,last=[100*z.count("1")/len(z) for z in measurements]
    matched=base.pair(a,b)
    return dict(rule=rule,seed=seed,scope=scope,first=first,old=old,last=last,ap=(old+last)/2,drop=first-old,
                kept=matched["both"],lost=matched["only_left"],gained=matched["only_right"],neither=matched["neither"])


def differences(scope,arms,groups):
    ids=[groups[0],groups[0],groups[1]]
    values=[]
    for x,y,index in zip(*arms,ids,strict=True):
        values.append([100*(int(i)-int(j)) for i,j,_ in zip(x,y,index,strict=True)])
    stats=[]
    for key,w in [('first',(1.,0.,0.)),('old',(0.,1.,0.)),('last',(0.,0.,1.)),
                  ('drop',(1.,-1.,0.)),('ap',(0.,.5,.5))]:
        by=defaultdict(float)
        gap=0.
        for coeff,x,y in zip(w,values,ids,strict=True):
            if not coeff:continue
            mean=sum(x)/len(x)
            gap+=mean*coeff
            for v,i in zip(x,y,strict=True):
                by[i]+=(v-mean)*coeff/len(x)
        assert abs(sum(by.values()))<1.e-6
        m=len(by)
        se=math.sqrt(m/(m-1)*sum(e*e for e in by.values()))
        stats.append(dict(scope=scope,metric=key,images=m,delta=gap,conditional_se=se,lower=gap-1.96*se,upper=gap+1.96*se))
    return stats


def main():
    raw,series,training,generation,motion=[],[],[],[],[]
    for rule in rules:
        row,r,measurements,train,lengths=read(rule)
        raw.append(r)
        series.append(measurements)
        training.extend(train)
        generation.extend(lengths)
        for task,z in enumerate(r['tasks']):
            for kind,s in z['memory']['motion'].items():
                motion.append(dict(rule=rule,task=task,block=kind,
                    **{key:format(x,'.12g') if isinstance(x,float) else x for key,x in s.items()}))
    assert raw[0]['loaded_norms']==raw[1]['loaded_norms']
    for key in ('ce','aux'):
        x,y=[r['tasks'][0]['train'][0][key] for r in raw]
        assert abs(x-y)<1.e-4,(key,x,y)
    results=[]
    errors=[]
    transitions=[]
    first_groups=[]
    paired=[]
    for scope in ['complete','original','remaining','new_images']:
        picks=[prior.select(scope,g) for g in prior.order]
        groups=[[g[i] for i in picked] for g,picked in zip(prior.order,picks,strict=True)]
        chosen=[]
        for arm,s in zip(rules,series,strict=True):
            a=[''.join(z[i] for i in idx) for z,idx in zip(s,[picks[0],*picks],strict=True)]
            results.append(scores(arm,a,43,scope))
            # Within-arm net changes, clustering by image. Other metrics use paired arms.
            z=results[-1]
            gap=differences(scope,[a,["0"*len(v) for v in a]],groups)[3]
            assert abs(gap["delta"]-z["drop"])<1.e-7
            transitions.append(dict(rule=arm,scope=scope,initial=z['kept']+z['lost'],final=z['kept']+z['gained'],
                retained_percent=100*z['kept']/(z['kept']+z['lost']),
                converted_percent=100*z['gained']/(z['gained']+z['neither']),
                net_drop=z['drop'],net_drop_se=gap["conditional_se"]))
            chosen.append(a)
        stats=differences(scope,chosen,groups)
        _,macro=prior.paired(series[0][1:],series[1][1:],scope)
        assert abs(macro["left_minus_right_pp"]-stats[-1]['delta'])<1.e-7
        assert abs(macro["conditional_image_se"]-stats[-1]['conditional_se'])<1.e-7
        for z in stats:
            assert abs(results[-2][z["metric"]]-results[-1][z["metric"]]-z["delta"])<1.e-7
        errors.extend(stats)
        for tag,x,y in zip(('first','old','last'),*chosen,strict=True):
            paired.append(dict(scope=scope,metric=tag,n=len(x),**base.pair(x,y)))
        (a,b,_),(c,d,_)=chosen
        for key in ['11','10','01','00']:
            subset=[i for i,(x,y) in enumerate(zip(a,c,strict=True)) if x+y==key]
            if not subset:continue
            pair=base.pair(''.join(b[i] for i in subset),''.join(d[i] for i in subset))
            first_groups.append(dict(scope=scope,first_history=key[0],first_reference=key[1],n=len(subset),
                final_history=pair['both']+pair['only_left'],final_reference=pair['both']+pair['only_right'],**pair))
    assert sum(v["n"] for v in first_groups if v["scope"]=="complete")==6265
    earlier=[prior.record(rule)[2] for rule in rules]
    p,m=prior.paired(*earlier,'complete')
    repeats=[]
    for target,old in zip(["old","last","ap"],[*p,m],strict=True):
        a,b=old["history"],old["reference"]
        c,d=results[0][target],results[1][target]
        for label,x,y in [(42,a,b),(43,c,d),("mean",(a+c)/2,(b+d)/2)]:
            repeats.append(dict(metric=target,seed=label,history=x,reference=y,delta=x-y))
    delta={v['metric']:v['delta'] for v in errors if v['scope']=="complete"}
    common=first_groups[0]
    assert common["first_history"]==common["first_reference"]=="1"
    record=dict(first_gap=delta['first'],recognition_gap=delta['old'],net_drop_gap=delta['drop'],
        identification_direction_repeated=delta["old"]>0 and p[0]['left_minus_right_pp']>0,
        mean_direction_repeated=delta["ap"]>0 and m['left_minus_right_pp']>0,
        retention_signal=delta["drop"]<0 and common['only_left']>common['only_right'],
        reference_net_forgetting=results[1]['drop']>0)
    (out/"decision.json").write_text(json.dumps(record,indent=2)+'\n')
    for name,records in [("scores",results),("transitions",transitions),("contrasts",errors),("initial_groups",first_groups),("paired",paired),
                         ("training",training),("generation",generation),("motion",motion),("seeds",repeats)]:
        new.save(name+".csv",records)
    print(results[:2],record)


if __name__=='__main__':
    main()
