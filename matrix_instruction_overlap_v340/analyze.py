"""Predeclared comparisons on distinct, disjoint development images."""
import csv
import itertools
import json
import math
from pathlib import Path
import statistics

here=Path(__file__).resolve().parent
cfg=json.loads((here/"plan.json").read_text())
out=here/"results"


def save(name,records):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def contrast(a,b):
    diff=[100*(int(u)-int(v)) for u,v in zip(a,b,strict=True)]
    return dict(n=len(diff),only_left=diff.count(100),only_right=diff.count(-100),
                change=statistics.mean(diff),se=statistics.stdev(diff)/math.sqrt(len(diff)))


def main():
    r=json.loads((out/"run-0.json").read_text())
    assert r['job']==cfg['jobs'][0] and r['rule']==cfg['rules'][0] and r['seed']==42
    assert r['trainable']==46637056 and r['total']==7088560128
    z=r['sample']
    assert z['distinct_excluded']==10082 and z['distinct_selected']==2048
    assert z['overlap']==z['official_test_overlap']==0
    assert [b['branch'] for b in r["branches"]]==["first","fixed","allowance","off"]
    initial,fixed,allowance,off=r['branches']
    assert all(b["deterministic"]==bool(i) for i,b in enumerate(r["branches"]))
    assert fixed["groups"]==allowance["groups"]==off["groups"]
    for other in (allowance,off):
        for j,key in itertools.product((0,1),("ce","aux","norm")):
            x,y=[arm['train'][j][key] for arm in (fixed,other)]
            assert math.isclose(x,y,rel_tol=.001,abs_tol=1.e-5)
    rows,traces,by=[],[],{}
    for j,arm in enumerate(r["branches"]):
        branch=arm["branch"]
        assert arm["task"]==int(j>0) and arm["constrained"]==[0,866,866,0][j]
        train=arm["train"]
        assert len(train)==64 and arm["memory"]["matrices"]==866
        for i,v in enumerate(train):
            assert v["step"]==i+1
            h=i/2 if i<2 else (1+math.cos(math.pi*(i-2)/62))/2
            assert abs(v['rate']-h)<1.e-9
            assert all(math.isfinite(v[k]) and v[k]>=0 for k in ("ce","aux","norm","seconds"))
        for label,z in arm["memory"]["motion"].items():
            traces.append(dict(branch=branch,kind=label,**z,
                last8=statistics.mean(v['ce'] for v in train[-8:]),
                first8=statistics.mean(v['ce'] for v in train[:8]),
                mean=statistics.mean(v['ce'] for v in train)))
        assert len(arm["eval"])==int(j>0)+1
        for k,ev in enumerate(arm["eval"]):
            assert ev["stage"]==int(j>0) and ev["task"]==k and ev["n"]==1024
            assert len(ev["bits"])==1024 and set(ev["bits"])<=set("01")
            assert ev['correct']==ev["bits"].count("1") and ev["accuracy"]==ev["correct"]*100/1024
        if not j:
            first=arm["eval"][0]
            continue
        a,b=arm["eval"]
        by[branch]=[a["bits"],b["bits"]]
        switch=contrast(first["bits"],a["bits"])
        rows.append(dict(branch=branch,initial=first["accuracy"],kept=first['correct']-switch["only_left"],
                         lost=switch["only_left"],learned=switch["only_right"],drop=switch["change"],
                         old=a["accuracy"],last=b["accuracy"],ap=(a["accuracy"]+b["accuracy"])/2,
                         acquisition=(first["accuracy"]+b["accuracy"])/2,cap_hits=a['at_limit']+b['at_limit']))
    checks=[]
    for kind,data in allowance["diagnostics"].items():
        valid=all(data[key]<.001 for key in ["max_work_before","max_length_excess","energy_weighted_write"])
        checks.append(dict(group=kind,**data,valid=valid and data["max_width"]<1.e-6))
    comparisons=[]
    details=[]
    for l,h in [("allowance","fixed"),("allowance","off"),("fixed","off")]:
        old,last=[contrast(a,b) for a,b in zip(by[l],by[h],strict=True)]
        comparisons.append(dict(left=l,right=h,old=old["change"],old_se=old["se"],
            last=last["change"],last_se=last["se"],ap=(old["change"]+last["change"])/2,
            ap_se=math.hypot(old["se"],last["se"])/2))
        for bit,tag in [('1','hit'),('0','miss')]:
            pair=[''.join(x for x,t in zip(by[k][0],first['bits'],strict=True) if t==bit) for k in (l,h)]
            details.append(dict(left=l,right=h,group=tag,**contrast(*pair)))
        details += [dict(left=l,right=h,group='all_old',**old),dict(left=l,right=h,group='all_last',**last)]
    gain,ret,_=comparisons
    audit=dict(numerical_check=all(c['valid'] for c in checks),
               learning=gain["ap"]>=1 and gain["last"]>0 and gain["old"]>=-1,
               retention=ret["old"]>=1 and ret["last"]>=-1 and ret["ap"]>0,
               retained_more_hits=rows[1]["kept"]>rows[2]["kept"],
               net_loss_without_history=rows[2]["drop"]>0)
    audit['supports_next_seed']=audit["numerical_check"] and audit["learning"] and audit["retention"]
    save('scores',rows)
    save('contrasts',comparisons)
    save('transitions',details)
    save('numerics',checks)
    save('motion',traces)
    (out/'decision.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    main()
