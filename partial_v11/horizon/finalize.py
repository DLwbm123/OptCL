import csv
import gzip
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from merge import collect


def main():
    out=Path('results')
    collect(out,('selection.json','calibration.csv'))
    with (out/'evaluation.csv').open() as f:
        rows=list(csv.DictReader(f))
    cap=json.loads((out/'selection.json').read_text())['cap']
    lines=['# Independent longer-horizon results','',f'B-phase budget {cap}; misses take {cap+1} steps. All means include every seed.','',
           '| Arm | Joint hits /64 | All three /64 | Strong loss at joint or cap | Capped steps | Steps / Adam | Time / Adam | Numeric bytes / Adam | Final weak loss | Final new loss |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    ends={}
    with gzip.open(out/'curves.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if int(r['step'])==96+cap:
                ends[(r['arm'],int(r['seed']))]=(float(r['Lw']),float(r['Lnew']))
    for arm in ('adam','whole','raw','white','oracle'):
        data=[r for r in rows if r['arm']==arm]
        assert sorted(int(r['seed']) for r in data)==list(range(89000,89064))
        def avg(key):
            return st.mean(float(r[key]) for r in data)
        state=max(int(r['state_bytes']) for r in data)
        if arm=='adam':
            steps0,ms0,state0=avg('joint_step'),avg('ms'),state
        hit=sum(int(r['joint_step'])<=cap for r in data)
        passed=sum(int(r['passed']) for r in data)
        weak,new=zip(*(ends[arm,s] for s in range(89000,89064)))
        lines.append(f"| {arm} | {hit} | {passed} | {avg('Lu_at_joint'):.5g} | {avg('joint_step'):.2f} | {avg('joint_step')/steps0:.3f} | {avg('ms')/ms0:.3f} | {state/state0:.3f} | {st.mean(weak):.5g} | {st.mean(new):.5g} |")
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
