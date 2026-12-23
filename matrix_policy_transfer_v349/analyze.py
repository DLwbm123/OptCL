"""Reconstruct episode-weighted windows and paired contrasts from counts, no GPU needed."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"

def read(p):
    return json.loads(p.read_text())

def write(p,rows):
    if not rows:
        return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def close(a,b,rtol=5e-6):
    assert math.isclose(a,b,rel_tol=rtol,abs_tol=1.e-4),(a,b)

def window(blocks):
    n=sum(r['sums'][5] for r in blocks)
    if not n:
        return None
    reward,v,c,h,l=[sum(r['sums'][i] for r in blocks)/n for i in range(5)]
    # All reward components were accumulated in FP32 before aggregation.
    assert abs(reward-(v+l-c-h)) <= .0002*max(1.,abs(v)+l+c+h)
    assert 1.<=l<=1000.
    return dict(reward=reward,progress=v,cost=c,contact=h,length=l,episodes=int(n))

def summarize(records,plan,names):
    curves,final,evals=[],[],[]
    b=plan['buffer']
    for rec in records:
        items=rec['blocks']
        slot=rec['slot']
        name=rec['rule']
        stage=rec['stage']
        n=rec['batches']
        assert rec['steps']==b*n and rec['updates']==n*b*plan['epochs']//plan['batch']
        assert rec['trainable']==191249 and rec['seed']==plan['seed']
        assert rec['mu']==plan['frictions'][stage-1]
        assert rec['sampled_mib']<plan['max_mib']
        prev=0
        for x in items:
            assert x['start']==prev<x['end']<=n
            assert x['contacts']<32*plan['worlds'] and x['constraints']<192
            prev=x['end']
            item=window([x])
            curves.append(dict(slot=slot,rule=name,stage=stage,step=prev*b,
                ret=item['reward'] if item else None,episodes=int(x['sums'][-1]),
                kl=x['logs'][2],clip=x['logs'][3],entropy=x['logs'][4],
                value_loss=x['logs'][1],control=item['cost'] if item else None))
        assert prev==n
        e,l=(round(plan[k]/b) for k in ('track_start','track_end'))
        scores=[]
        for k,blocks in [('early',[z for z in items if z['end']<=e]),
                         ('late',[z for z in items if z['start']>=n-l]),('overall',items)]:
            val=window(blocks)
            if val is None:raise ValueError((slot,k,'no complete episode'))
            close(val["reward"],rec[k]['means'][0])
            assert val['episodes']==rec[k]['episodes']
            scores.append(val)
        hist=[]
        assert len(rec["evaluation"])==stage
        for j,measure in enumerate(rec['evaluation'],1):
            values=measure['episode_returns']
            assert measure["stage"]==j and len(values)==plan["holdout_episodes"]
            v=mean(values)
            close(v,measure["means"][0],.0001)
            hist.append(v)
            evals.append(dict(rule=name,stage=stage,test=j,mean=v,episodes=len(values),
                              action_cost=measure['means'][2],length=measure['means'][-1]))
        allv=scores[-1]
        def avg(i):
            return sum(x["logs"][i]*(x["end"]-x["start"]) for x in items)/n
        final.append(dict(rule=name,stage=stage,slot=slot,mu=rec['mu'],
            start=scores[0]['reward'],end=scores[1]['reward'],mean=allv['reward'],
            episode_count=allv['episodes'],episode_length=allv['length'],
            mean_forward=allv['progress'],mean_control=allv['cost'],mean_contact=allv['contact'],
            kl=avg(2),clipped=avg(3),entropy=avg(4),vf_mse=avg(1),
            evaluation=hist[-1],all_surfaces=mean(hist),
            sps=b*n/rec['training_seconds'],sampled_mib=rec['sampled_mib'],
            torch_peak_mib=rec['pytorch_peak_bytes']/2**20,history_bytes=rec['state_bytes']))
    detail=[]
    for rule in names:
        for stage in range(1,max(v["stage"] for v in final)+1):
            row=next((v for v in final if v["rule"]==rule and v["stage"]==stage),None)
            if row is None:
                if stage!=1:continue
                row=next(v for v in final if v["slot"]==0)
            prev=[v for v in detail if v["rule"]==rule and v["stage"]<stage]
            old=[v["mean"] for v in evals if v["rule"]==rule and v["stage"]==stage and v["test"]<stage]
            assert len(old)==len(prev)
            detail.append(dict(**{**row,'rule':rule},seen_old=mean(old) if old else None,
                old_drop=mean(r['evaluation']-x for r,x in zip(prev,old)) if old else None))
    contrasts=[]
    for r in names:
        if r=="full":continue
        for v in detail:
            if v["stage"]==1 or v["rule"]!="full":continue
            c=next((x for x in detail if x["stage"]==v["stage"] and x["rule"]==r),None)
            if c is not None:
                contrasts.append(dict(against=r,stage=v["stage"],**{k:v[k]-c[k] for k in
                    ("start","end","mean","evaluation","seen_old","old_drop","all_surfaces")}))
    return curves,final,evals,detail,contrasts

def main():
    p=read(here/"plan.json")
    s=read(out/"schedule.json")
    order=s["order"]
    lengths=s["lengths"]
    failed=p["version"]==349 and (out/"diagnosis.json").exists()
    if failed:
        audit=read(out/"diagnosis.json")
        assert order[:3]==[[0,"full",None],[0,"tuned",None],[1,"full",0]]
        assert audit["stage"]==2 and audit["parent"]==0 and not (out/"run-2.json").exists()
        assert any(q["bad"] for q in audit["checks"]["full"])
        assert all(0<len(v)<=audit["limit"] for v in audit["checks"].values())
        order=order[:2]
        lengths=lengths[:1]
    records=[]
    for i,(t,r,q) in enumerate(order):
        obj=read(out/f"run-{i}.json")
        assert (obj['slot'],obj['stage']-1,obj['rule'],obj['parent'])==(i,t,r,q)
        assert obj['batches']==s['lengths'][t]
        records.append(obj)
    names=p["rules"] if not failed else ["tuned","full"]
    curves,raw,evals,detail,contrasts=summarize(records,p,names)
    for name,data in [('curve',curves),('stages',detail),('revisit',evals),('paired',contrasts)]:
        write(out/(name+'.csv'),data)
    res=dict(physical_steps=sum(x['steps'] for x in records),
             updates=sum(x['updates'] for x in records),
             train_s=sum(x['training_seconds'] for x in records),
             eval_s=sum(x['evaluation_seconds'] for x in records),
             max_sampled_mib=max(x['sampled_mib'] for x in records),
             max_torch_mib=max(x['pytorch_peak_bytes']/2**20 for x in records),
             planned_per_rule=sum(s['lengths'])*p["buffer"],per_rule=sum(lengths)*p['buffer'],
             completed=len(lengths),shared_first_only=failed,
             status="failed_at_switch" if failed else "complete")
    res['performance']={}
    for rule in names:
        rows=[r for r in detail if r["rule"]==rule and (failed or r["stage"]>1)]
        assert len(rows)==(1 if failed else len(lengths)-1)
        res["performance"][rule]={k:mean(r[k] for r in rows) if rows[0][k] is not None else None for k in
            ("start","end","mean","evaluation","seen_old","old_drop","all_surfaces","kl","clipped")}
    (out/"summary.json").write_text(json.dumps(res,indent=1,allow_nan=False)+"\n")
    print(res)

if __name__=="__main__":
    main()
