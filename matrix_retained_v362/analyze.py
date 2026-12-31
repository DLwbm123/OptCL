"""Use source counts for all differences, including the same-seed controls."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
out=here/"results"
sys.path.insert(0,str(here.parent))
from matrix_continuous_v361 import analyze as previous


def write(name,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    plan=json.loads((here/"plan.json").read_text())
    old=json.loads((previous.HERE/"plan.json").read_text())
    assert plan['version']==362 and plan['rules']==['all','select','carry']
    for k in ("models","seeds","orders","split","batch_size","epochs","resolution",
              "parameters","constant","history_rank","every","interval","source","rate","graph"):
        assert plan[k]==old[k]
    rows,_,_=previous.analyze(old,False)
    cells=[]
    report={}
    for i,arm in enumerate(plan["rules"]):
        r=json.loads((out/f"run-{i}.json").read_text())
        assert r["job"]==old["jobs"][0]
        rows.append(previous.read_run(plan,i,r,cells))
        filters=r['filters']
        assert [v['tick'] for v in filters]==list(range(20,781,20))
        assert filters[0]['rank']==0
        n=0
        for stage in r['stages']:
            n+=stage['steps']
            a=stage['checks']
            assert a['tick']==n and a['changes']==n//20
            assert a['samples']==(n+9)//10 and a['totals']['count']==n*52
        t=a['totals']
        assert all(math.isfinite(x) for x in t.values())
        # 20 warm-up steps plus one 20-step comparison block. Final refresh unused.
        windows=filters[1:-1]
        report[arm]=dict(rank_per_matrix=mean(z['rank'] for z in windows)/52,
                         mass_per_matrix=mean(z['mass'] for z in windows)/52,
                         overlap_share=sum(z['overlap'] for z in windows)/sum(z['rank'] for z in windows),
                         max_gram_error=max(z['gram_error'] for z in filters),
                         energy_share=t['protected_sq']/t['proposal_sq'],
                         relative_correction=math.sqrt(t['correction_sq']/t['base_sq']),
                         uphill_fraction=t['uphill']/t['count'],
                         state_mib=a['history_bytes']/2**20,
                         motion_sq=t['motion_sq'],work=t['work'])
    scores={r['rule']:r for r in rows}
    assert len(rows)==len(scores)==9 and len({r["device"] for r in rows})==1
    pairs=[]
    for arm in plan["rules"]:
        for other in ("select","all","none","low","full","boundary","reference"):
            if arm==other:continue
            a,b=scores[arm],scores[other]
            pairs.append(dict(candidate=arm,control=other,
                         **{k:a[k]-b[k] for k in previous.METRICS}))
    delta=next(r for r in pairs if r['candidate']=='carry' and r['control']=='select')
    decisions=dict(ap=delta['ap']>0,old=delta['old']>0,
                   learn=delta['learn']>=-1.,last=delta['last']>=-1.)
    for r in rows:
        r["version"]=362 if r["rule"] in plan["rules"] else 361
    write("runs.csv",rows)
    write("pairs.csv",pairs)
    write("cells.csv",cells)
    result=dict(primary="carry",control="select",delta=delta,development_only=True,
                tests=decisions,primary_pass=all(decisions.values()),diagnostics=report,
                new_steps=2340,device=rows[0]["device"])
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Retention check",decisions,all(decisions.values()))


if __name__=="__main__":
    main()
