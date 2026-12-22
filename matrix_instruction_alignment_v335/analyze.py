"""Projector contrasts, using the same question groups and validation as v331."""
import importlib.util
import json
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
prior=here.parent/"matrix_instruction_pair_v331"
sys.path.insert(0,str(prior))
from precision import image_errors


def reader(folder):
    spec=importlib.util.spec_from_file_location("paired_reader",prior/"analyze.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.out=folder/"results"
    mod.cfg=json.loads((folder/"plan.json").read_text())
    return mod


base=reader(prior)
now=reader(here)
save=now.save
names=["first","old","new"]


def read_one(group,rule):
    i=group.cfg["rules"].index(rule)
    r,traces=group.read(i)
    a,b,c=r["evaluation"]
    rates=[x["accuracy"] for x in [a,b,c]]
    change=base.pair(a["bits"],b["bits"])
    row=dict(init="random" if group is base else "pretrained",rule=rule,learned=rates[0],old=rates[1],
             last=rates[2],ap=sum(rates[1:])/2,drop=rates[0]-rates[1],
             acquisition=(rates[0]+rates[2])/2,lost=change["only_left"],gained=change["only_right"],
             cap_hits=sum(x["at_limit"] for x in [a,b,c]),seconds=r["seconds"],
             peak_allocated_gib=r["peak_allocated"]/2**30)
    assert abs(row["ap"]-row["acquisition"]+.5*row["drop"])<1.e-7
    return row,r,traces


def describe(v):
    assert len(v['bits'])==v['n'] and v['correct']==v['bits'].count('1')
    assert 0<v["most_frequent"]<=v["n"] and 0<=v["empty"]<=v["most_frequent"]
    assert abs(100*v['correct']/v['n']-v['accuracy'])<1.e-8
    return {k:v[k] for k in ("n","correct","accuracy","empty","unique","most_frequent",
                               "mean_tokens","max_tokens","limit","cap_without_eos")}


def zero(records):
    assert [(v["stage"],v["task"]) for v in records]==[(-2,0),(-2,1),(-1,0),(-1,1)]
    rows=[]
    for v in records:
        assert v["limit"]==64 and v["n"]==256
        rows.append(dict(init="random" if v['stage']==-2 else "pretrained",
                         task=now.cfg["tasks"][v["task"]],**describe(v)))
    return rows


def images(data):
    rows=[]
    for key,v in zip(names,data["evaluation"],strict=True):
        w=v['mismatch']
        assert w["limit"]==v["limit"]==1024 and w["n"]==now.cfg["wrong_n"]
        assert 0<=w["changed"]<=w["n"]
        describe(v)
        describe(w)
        true=v['bits'][:w['n']]
        paired=base.pair(true,w['bits'])
        rows.append(dict(rule=data["rule"],checkpoint=key,n=w['n'],offset=w["shift"],
                         real=true.count('1'),wrong=w["correct"],changed=w['changed'],
                         changed_percent=100*w["changed"]/w["n"],real_cap_full=v['cap_without_eos'],
                         wrong_cap=w['cap_without_eos'],**paired))
    return rows


def signed_gap(left,right):
    return [dict(bits=[int(x)-int(y) for x,y in zip(a["bits"],b["bits"],strict=True)])
            for a,b in zip(left,right,strict=True)]


def analyze():
    rows=[]
    evals={}
    measured=[]
    zero_rows=[]
    images_rows=[]
    motion=[]
    train=[]
    initialized={}
    for group in [base,now]:
        for rule in base.cfg['rules']:
            row,r,traces=read_one(group,rule)
            tag=row["init"]+'_'+rule
            rows.append(row)
            evals[tag]=r["evaluation"]
            if group is now:
                initialized[rule]=r
                if rule=="reference":
                    zero_rows=zero(r["zero"])
                else:
                    assert not r["zero"]
                for label,v in zip(names,r["evaluation"],strict=True):
                    measured.append(dict(rule=rule,checkpoint=label,**describe(v)))
                images_rows.extend(images(r))
                for k,task in enumerate(r['tasks']):
                    for name,values in task['memory']['motion'].items():
                        motion.append(dict(rule=rule,task=k,block=name,
                                           **{x:format(y,'.12g') if isinstance(y,float) else y
                                              for x,y in values.items()}))
            train.extend(dict(init=row['init'],**t) for t in traces)
    first,second=initialized.values()
    assert first['loaded_norms']==second['loaded_norms']
    for z in ['ce','aux']:
        x,y=[r["tasks"][0]["train"][0][z] for r in initialized.values()]
        assert abs(x-y)<1.e-4
    contrasts=[]
    questions=[]
    for left,right in [('random_history','random_reference'),('pretrained_history','pretrained_reference'),
                       ('pretrained_history','random_history'),('pretrained_reference','random_reference')]:
        contrasts.extend(image_errors(left,right,evals[left],evals[right]))
        for key,a,b in zip(names,evals[left],evals[right],strict=True):
            questions.append(dict(left=left,right=right,checkpoint=key,**base.pair(a['bits'],b['bits'])))
    for init in ('pretrained','random'):
        evals[init+'_gap']=signed_gap(evals[init+'_history'],evals[init+'_reference'])
    contrasts.extend(image_errors('pretrained_gap','random_gap',evals['pretrained_gap'],evals['random_gap']))
    assert all(abs(x['paired_change']-y['paired_change']-z['paired_change'])<1.e-7
               for x,y,z in zip(contrasts[6:12],contrasts[:6],contrasts[-6:],strict=True))
    for file,content in [("scores",rows),("initial",zero_rows),("contrasts",contrasts),
                         ("generation",measured),("counterfactual",images_rows),("motion",motion),("training",train)]:
        save(file+".csv",content)
    save("paired_questions.csv",questions)
    # Post-hoc description of the four groups at the first evaluation.
    a,b=[v["bits"] for v in evals["pretrained_history"][:2]]
    c,d=[v["bits"] for v in evals["pretrained_reference"][:2]]
    common=[]
    for initial in ("11","10","01","00"):
        idx=[i for i,(x,y) in enumerate(zip(a,c,strict=True)) if x+y==initial]
        matches=base.pair("".join(b[i] for i in idx),"".join(d[i] for i in idx))
        common.append(dict(first_history=int(initial[0]),first_reference=int(initial[1]),n=len(idx),
                           final_history=matches["both"]+matches["only_left"],
                           final_reference=matches["both"]+matches["only_right"],**matches))
    assert sum(z["n"] for z in common)==len(a)
    save("initial_groups.csv",common)
    print("validated",len(rows),len(zero_rows),len(contrasts),len(questions))


if __name__=="__main__":
    analyze()
