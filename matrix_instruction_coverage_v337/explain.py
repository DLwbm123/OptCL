"""Secondary decomposition on the repeated questions. The full-set endpoint stays primary."""
from analyze import long,record,base,image_errors,cfg
from matrix_instruction_alignment_v335.analyze import signed_gap


def describe(steps,data):
    ((a,b,c),(d,e,f))=[[r["bits"] for r in arm] for arm in data]
    for field,x,y in zip(("first","old","last"),[a,b,c],[d,e,f],strict=True):
        yield dict(steps=steps,checkpoint=field,**base.pair(x,y))


def common(steps,data):
    ((a,b,_),(c,d,_))=[[r["bits"] for r in arm] for arm in data]
    rows=[]
    for initial in ("11","10","01","00"):
        idx=[i for i,(x,y) in enumerate(zip(a,c,strict=True)) if x+y==initial]
        if not idx:
            continue
        v=base.pair(''.join(b[i] for i in idx),''.join(d[i] for i in idx))
        rows.append(dict(steps=steps,first_history=initial[0],first_reference=initial[1],n=len(idx),
                         final_history=v['both']+v['only_left'],final_reference=v['both']+v['only_right'],**v))
    assert sum(z["n"] for z in rows)==256
    assert sum(z["final_history"]-z["final_reference"] for z in rows)==b.count("1")-d.count("1")
    return rows


def run():
    assert cfg["rules"]==["history","reference"]
    entries=[record(rule) for rule in cfg["rules"]]
    old=[r[5]['evaluation'] for r in entries]
    new=[r[1]['evaluation'] for r in entries]
    contrasts=[]
    common_rows=[]
    paired=[]
    scores=[]
    for steps,items in [(64,old),(256,new)]:
        common_rows.extend(common(steps,items))
        paired.extend(describe(steps,items))
        contrasts.extend(image_errors('history_'+str(steps),'reference_'+str(steps),*items))
        for name,(a,b,c) in zip(cfg["rules"],items,strict=True):
            v=base.pair(a["bits"],b["bits"])
            learned,final,last=[m["accuracy"] for m in [a,b,c]]
            scores.append(dict(steps=steps,arm=name,learned=learned,old=final,last=last,ap=(final+last)/2,
                               lost=v["only_left"],gained=v["only_right"],kept=v["both"],drop=learned-final))
    budget=[]
    for rule,a,b in zip(cfg["rules"],new,old,strict=True):
        for stage,x,y in zip(("first","old","last"),a,b,strict=True):
            budget.append(dict(rule=rule,checkpoint=stage,**base.pair(x["bits"],y["bits"])))
    long.save("budget_pairs.csv",budget)
    delta=image_errors("gap_256","gap_64",signed_gap(*new),signed_gap(*old))
    assert all(abs(v["paired_change"]-u["paired_change"]-w["paired_change"])<1.e-7
               for u,v,w in zip(contrasts[:6],contrasts[6:],delta,strict=True))
    for name,rows in [('initial_groups',common_rows),('paired_questions',paired),
                      ('short_and_long',scores),('gap_change',contrasts+delta)]:
        long.save(name+'.csv',rows)
    print(common_rows[4:])
    print(delta)


if __name__=="__main__":
    run()
