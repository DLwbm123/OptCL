"""Merge successful shards and check online outcomes against every saved curve."""
import csv
import gzip
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ARMS = ('base','drift','response')
TARGET = .0025


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def merge(out, prefix, name):
    opener = gzip.open if name.endswith('.gz') else open
    header = None
    with opener(out/(prefix+name),'wt',newline='') as dst:
        for i in (0,1):
            path = Path(f'part{i}/results')/(prefix+name)
            with opener(path,'rt',newline='') as src:
                line = src.readline()
                if header is None:
                    header = line
                    dst.write(line)
                assert line == header
                shutil.copyfileobj(src,dst)
            if name=='evaluation.csv':
                assert all(int(r['seed'])%2==i for r in read(path))


def audit(out, prefix, start):
    rows = read(out/(prefix+'evaluation.csv'))
    by = {(r['arm'],int(r['seed'])): r for r in rows}
    seeds = range(start,start+64)
    arms = ARMS if prefix else (*ARMS,'adam')
    assert len(rows)==len(by)==len(arms)*64 and all((a,s) in by for a in arms for s in seeds)
    counts, hits, weak = Counter(), {}, set()
    with gzip.open(out/(prefix+'curves.csv.gz'),'rt') as source:
        for r in csv.DictReader(source):
            k = r['arm'],int(r['seed'])
            t = int(r['step'])
            assert t == counts[k]
            counts[k] += 1
            if t>=96 and float(r['Lw'])<=TARGET:
                weak.add(k)
                if float(r['Lnew'])<=.1 and k not in hits:
                    hits[k] = t-96,int(float(r['Lu'])<=TARGET)
    assert counts.keys()==by.keys() and set(counts.values())=={1121}
    windows = defaultdict(list)
    for r in read(out/(prefix+'windows.csv')):
        windows[r['arm'],int(r['seed'])].append(r)
    for k,r in by.items():
        assert hits.get(k,(1025,0))==(int(r['joint_step']),int(r['passed']))
        if k[0]=='adam':
            continue
        events = json.loads(r['promotions'])
        end = events[0][0] if events else 1116
        ws = windows[k]
        assert [int(w['step']) for w in ws]==list(range(12,end+1,12))
        assert [int(w['step']) for w in ws if int(w['accepted'])]==([end] if events else [])
        assert all(int(w['accepted'])==int(int(w['energy_ok']) and float(w['upper'])<=TARGET) for w in ws)
        if events and end<=96:
            assert math.isclose(events[0][3],float(ws[-1]['write_population']),abs_tol=1e-10)
    return by,windows,seeds,weak


def first(row):
    events = json.loads(row['promotions'])
    return events[0] if events and events[0][0]<=96 else None


def passed(row):
    return int(row['passed'])


def matched(pairs):
    both,win,loss = pairs[1,1],pairs[0,1],pairs[1,0]
    n = win+loss
    p = min(1,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
    return f'{both} | {win} | {loss} | {pairs[0,0]} | {p:.5g}'


def report(out, archive):
    by,windows,seeds,weak = audit(out,'',110000)
    old,ow,hs,_ = audit(out,'history_',100000)
    prior = {(r['arm'],int(r['seed'])):r for r in read(archive)}
    for s in hs:
        b,j = old['base',s],prior['joint',s]
        assert (b['passed'],b['joint_step'])==(j['passed'],j['joint_step'])
        src,dst = json.loads(b['promotions']),json.loads(j['promotions'])
        assert [k[0] for k in src]==[k[0] for k in dst]
        assert math.isclose(src[0][3],dst[0][3],abs_tol=1e-9)

    lines = ['# v0.14 首锚验收结果','','## 新种子，GPU 主实验','',
             '| 验收规则 | 弱方向和新任务联合达标 | 三项达标 | 平均封顶步数 | 步数 / Adam | 耗时 ms | 时间 / Adam | 状态字节 | 状态 / Adam | CUDA 峰值 MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def avg(a,key,ss=seeds):
        return mean(float(by[a,s][key]) for s in ss)
    for a in ('adam',*ARMS):
        g=[by[a,s] for s in seeds]
        steps,ms=avg(a,'joint_step'),avg(a,'ms')
        state=max(int(r['state_bytes']) for r in g)
        ref=max(int(by['adam',s]['state_bytes']) for s in seeds)
        lines.append(f'| {a} | {sum(int(r["joint_step"])<=1024 for r in g)}/64 | {sum(map(passed,g))}/64 | {steps:.2f} | {steps/avg("adam","joint_step"):.3f} | {ms:.1f} | {ms/avg("adam","ms"):.3f} | {state} | {state/ref:.3f} | {max(int(r["peak_cuda_bytes"]) for r in g)/2**20:.2f} |')
    lines+=['','| 配对（三项达标） | 共同成功 | 新增 | 丢失 | 共同失败 | 双侧精确 McNemar p |','|---|---:|---:|---:|---:|---:|']
    for a in ARMS[1:]:
        pairs=Counter((passed(by['base',s]),passed(by[a,s])) for s in seeds)
        lines.append(f'| {a} 对 base | {matched(pairs)} |')
    lines+=['','## 旧阶段首锚和最终结局','','| 规则 | 风险达标首锚 | 超阈首锚 | 切换时空槽 | 首锚写入步中位数（已写） | 三组各自三项通过数（达标 / 超阈 / 空槽） | 弱轴从未达标 |',
            '|---|---:|---:|---:|---:|---|---:|']
    def group(r):
        e=first(r)
        return 'none' if not e else ('low' if e[3]<=TARGET else 'high')
    for a in ARMS:
        gs=defaultdict(list)
        for s in seeds:
            gs[group(by[a,s])].append(s)
        steps=[first(by[a,s])[0] for s in seeds if first(by[a,s])]
        hits=' / '.join(str(sum(passed(by[a,s]) for s in gs[k])) for k in ('low','high','none'))
        lines.append(f'| {a} | {len(gs["low"])} | {len(gs["high"])} | {len(gs["none"])} | {median(steps) if steps else "—"} | {hits} | {sum((a,s) not in weak for s in seeds)} |')
    lines+=['','## 首锚拦截、后续重新提名与旧队列复核','',
            '仅在实验臂和对照均未提前写锚时对齐同一候选。提前写锚已经改变后续轨迹，单列为提前写入。合格以写入后的总体方向风险判定。','',
            '| 队列 | 实验臂 | 基线坏首锚 | 提前写入 | 同点拒绝 | 拒绝后旧阶段再写合格锚 | 同点拒绝后最终成功 | 基线坏锚组最终成功（全部路径） |','|---|---|---:|---:|---:|---:|---:|---:|']
    for tag,rows,win,ss in [('新',by,windows,seeds),('旧',old,ow,hs)]:
        for a in ARMS[1:]:
            bad=[s for s in ss if group(rows['base',s])=='high']
            early=blocked=later=rescued=0
            for s in bad:
                t=first(rows['base',s])[0]
                same=next((w for w in win[a,s] if int(w['step'])==t),None)
                if same is None:
                    early+=1
                elif not int(same['accepted']):
                    blocked+=1
                    later+=group(rows[a,s])=='low'
                    rescued+=passed(rows[a,s])
            lines.append(f'| {tag} | {a} | {len(bad)} | {early} | {blocked} | {later} | {rescued} | {sum(passed(rows[a,s]) for s in bad)} |')
    lines+=['','## 旧监督仍可用时，对好候选的误拒（新队列）','',
            '按各自实际轨迹统计全部首槽窗，仅考虑能量门通过的候选。总体风险达标依据该窗末次更新后的实际参数。不同规则会改变后续可见的候选，窗口计数为描述性结果。','',
            '| 规则 | 总体风险合格窗 | 其中拒绝 | 参考风险合格窗 | 其中拒绝 | 原规则能写合格首锚的种子中，同点拒绝数 | 同点拒绝后切换前仍无锚 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        good_pop=[];good_ref=[]
        rejected_at_base=[]
        for s in seeds:
            for w in windows[a,s]:
                if int(w['step'])>96 or not int(w['energy_ok']):
                    continue
                if float(w['write_population'])<=TARGET:
                    good_pop.append(w)
                if float(w['write_reference'])<=TARGET:
                    good_ref.append(w)
                base_event=first(by['base',s])
                if (base_event and base_event[3]<=TARGET and int(w['step'])==base_event[0]
                        and not int(w['accepted'])):
                    rejected_at_base.append(s)
        lines.append(f'| {a} | {len(good_pop)} | {sum(not int(w["accepted"]) for w in good_pop)} | {len(good_ref)} | {sum(not int(w["accepted"]) for w in good_ref)} | {len(rejected_at_base)} | {sum(first(by[a,s]) is None for s in rejected_at_base)} |')
    retained=[s for s in hs if passed(prior['joint',s]) and not passed(prior['original',s])]
    bad=[s for s in hs if group(old['base',s])=='high']
    remaining=[s for s in hs if group(old['base',s])=='low' and not passed(old['base',s])]
    assert (len(retained),len(bad),len(remaining))==(18,12,6)
    lines+=['','| 旧队列（CPU，机制复核） | 三项达标 | 原 18 个新增成功保留 | 原 12 个坏锚组成功 | 另 6 个弱方向失败转成功 |','|---|---:|---:|---:|---:|']
    for a in ARMS:
        count=lambda ss:sum(passed(old[a,s]) for s in ss)
        lines.append(f'| {a} | {count(hs)}/64 | {count(retained)}/18 | {count(bad)}/12 | {count(remaining)}/6 |')
    lines+=['','## 新队列两张卡的时间比','', '| 物理 GPU | base / Adam | drift / Adam | response / Adam |','|---|---:|---:|---:|']
    for part in (0,1):
        ss=seeds[part::2]
        lines.append('| '+str(part+6)+' | '+' | '.join(f'{avg(a,"ms",ss)/avg("adam","ms",ss):.3f}' for a in ARMS)+' |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    assert Path('exit.txt').read_text().strip()=='0'
    out=Path('results')
    out.mkdir(exist_ok=True)
    runtime=[json.loads(Path(f'part{i}/results/runtime.json').read_text()) for i in (0,1)]
    assert [r['gpu'] for r in runtime]==[6,7]
    (out/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    for prefix in ('','history_'):
        for name in ('curves.csv.gz','evaluation.csv','windows.csv'):
            merge(out,prefix,name)
    report(out,Path(sys.argv[1]))
