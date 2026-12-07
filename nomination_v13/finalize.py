"""Run in the experiment directory after both workers exit successfully."""
import csv
import gzip
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def merge(out):
    assert Path('exit.txt').read_text().strip() == '0'
    shards = [Path(f'part{i}/results') for i in range(2)]
    runtime = [json.loads((p / 'runtime.json').read_text()) for p in shards]
    assert [r['physical_gpu'] for r in runtime] == [6, 7]
    out.mkdir(exist_ok=True)
    (out / 'runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
    for name in ('evaluation.csv', 'second.csv', 'curves.csv.gz'):
        opener = gzip.open if name.endswith('.gz') else open
        with opener(out / name, 'wt', newline='') as target:
            header = None
            for i, shard in enumerate(shards):
                with opener(shard / name, 'rt', newline='') as source:
                    line = source.readline()
                    if header is None:
                        header = line
                        target.write(line)
                    assert line == header
                    shutil.copyfileobj(source, target)
                if name == 'evaluation.csv':
                    assert {int(r['seed']) for r in read(shard / name)} == set(range(100000+i, 100064, 2))


def summarize(out):
    seeds = range(100000, 100064)
    arms = ('adam', 'original', 'joint')
    rows = read(out / 'evaluation.csv')
    by = {(r['arm'], int(r['seed'])): r for r in rows}
    assert len(rows) == len(by) == 192 and all((a,s) in by for a in arms for s in seeds)
    seconds = read(out / 'second.csv')
    audited = {(r['arm'], int(r['seed'])): r for r in seconds}
    assert len(audited) == len(seconds)
    counts, hit, weak_hit, new_hit = Counter(), {}, set(), set()
    with gzip.open(out / 'curves.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            k = (r['arm'], int(r['seed']))
            t = int(r['step'])
            assert t == counts[k]
            counts[k] += 1
            if t >= 96:
                weak = float(r['Lw']) <= .0025
                new = float(r['Lnew']) <= .1
                if weak:
                    weak_hit.add(k)
                if new:
                    new_hit.add(k)
                if weak and new and k not in hit:
                    hit[k] = (t-96, float(r['Lu']) <= .0025)
    assert counts.keys() == by.keys() and set(counts.values()) == {1121}
    old = {}
    for k, r in by.items():
        assert hit.get(k, (1025, False)) == (int(r['joint_step']), bool(int(r['passed'])))
        events = json.loads(r['promotions'])
        old[k] = events[0] if events and events[0][0] <= 96 else None
        second = events[1] if len(events) == 2 and events[1][0] > 96 else None
        assert bool(second) == (k in audited)
        if second:
            assert second[0] == int(audited[k]['step'])
            assert math.isclose(second[2], float(audited[k]['weak_overlap']), abs_tol=1e-10)

    lines = ['# 64 个新种子的在线提名配对结果','',
             'original 为 v0.12 原提名，joint 为联合回归提名。两者使用相同的联合回归验证器。首次同时学会弱方向和新任务时评估旧强方向。未联合达标按 1025 步计。','',
             '| 提名 / 参照 | 联合达标 | 三项达标 | 平均步数 | 步数 / Adam | 累计 ms | 耗时 / Adam | 持久状态 / Adam | CUDA 峰值 MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def metric(arm, name, subset=seeds):
        return mean(float(by[arm,s][name]) for s in subset)
    def passed(arm,s):
        return bool(int(by[arm,s]['passed']))
    for a in arms:
        steps, ms = metric(a, 'joint_step'), metric(a, 'ms')
        state = max(int(by[a,s]['state_bytes']) for s in seeds)
        base = max(int(by['adam',s]['state_bytes']) for s in seeds)
        peak = max(int(by[a,s]['peak_cuda_bytes']) for s in seeds) / 2**20
        lines.append(f'| {a} | {sum((a,s) in hit for s in seeds)}/64 | {sum(passed(a,s) for s in seeds)}/64 | {steps:.2f} | {steps/metric("adam","joint_step"):.3f} | {ms:.2f} | {ms/metric("adam","ms"):.3f} | {state/base:.3f} | {peak:.2f} |')
    lines += ['', '## 配对结局', '', '| 指标 | 两者成功 | 新增 | 丢失 | 两者失败 | 双侧精确 McNemar p |', '|---|---:|---:|---:|---:|---:|']
    for label, test in [('三项达标', passed), ('联合达标', lambda a,s: (a,s) in hit), ('旧阶段首锚',lambda a,s: bool(old[a,s]))]:
        pairs = Counter((test('original',s), test('joint',s)) for s in seeds)
        win, loss = pairs[False,True], pairs[True,False]
        n = win + loss
        p = min(1, 2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
        lines.append(f'| {label} | {pairs[True,True]} | {win} | {loss} | {pairs[False,False]} | {p:.5g} |')
    lines += ['', '## 旧阶段首锚与最终结果', '', '| 提名 | 首锚 | 种子 | 联合达标 | 三项达标 |', '|---|---|---:|---:|---:|']
    for a in arms[1:]:
        for group in ('达标', '超阈', '未写入'):
            g = [s for s in seeds if ('未写入' if old[a,s] is None else '达标' if old[a,s][3] <= .0025 else '超阈') == group]
            lines.append(f'| {a} | {group} | {len(g)} | {sum((a,s) in hit for s in g)} | {sum(passed(a,s) for s in g)} |')
    lines += ['', '## 同一种子的旧阶段首锚变化', '',
              '| 原提名已写 | 新提名已写 | 种子 | 原提名三项达标 | 新提名三项达标 | 新增 | 丢失 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for before in (False, True):
        for after in (False, True):
            g = [s for s in seeds if bool(old['original',s]) == before and bool(old['joint',s]) == after]
            base = {s for s in g if passed('original',s)}
            new = {s for s in g if passed('joint',s)}
            lines.append(f'| {int(before)} | {int(after)} | {len(g)} | {len(base)} | {len(new)} | {len(new-base)} | {len(base-new)} |')
    lines += ['', '## B 段第二锚', '', '风险超阈均指大于 0.0025。样本条件风险使用四批中激活弱轴的 32 个合成样本，去掉标签噪声；总体 Lw 是同一步参数下弱轴的解析损失。近纯弱轴行是上一行的子集。逐事件见 second.csv。','',
              '| 提名 | 旧阶段首锚 | 种子分母 | B 段写第二锚 | 验证上界中位数 | 激活样本条件风险中位数 | 条件风险超阈 | 平均更新前 Lw 超阈 | 写入后 Lw 超阈 | 三项失败（写锚者） |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms[1:]:
        for label, admitted, pure in [('已写入',True,False), ('未写入',False,False), ('未写入，第二锚近纯弱轴',False,True)]:
            g = [(a,s) for s in seeds if bool(old[a,s]) == admitted]
            keys = [k for k in g if k in audited and (not pure or float(audited[k]['weak_overlap']) >= .99)]
            vals = lambda field: [float(audited[k][field]) for k in keys]
            med = lambda field: f'{median(vals(field)):.5f}' if keys else '—'
            over = lambda field: sum(v > .0025 for v in vals(field))
            lines.append(f'| {a} | {label} | {len(g)} | {len(keys)} | {med("gate_upper")} | {med("active_clean")} | {over("active_clean")} | {over("weak_loss_pre")} | {over("weak_loss_post")} | {sum(not passed(*k) for k in keys)} |')
    lines += ['', '## 失败归因与计时分层', '']
    for a in arms[1:]:
        misses = [(a,s) for s in seeds if not passed(a,s)]
        lines.append(f'- {a} 的 {len(misses)} 条失败中，{sum(k in new_hit and k not in weak_hit for k in misses)} 条学会新任务但弱方向从未达标，{sum(k in hit for k in misses)} 条在首次联合达标时旧强方向超阈。')
        for parity in (0,1):
            g = seeds[parity::2]
            lines.append(f'- GPU {6+parity}，{a} 三项通过 {sum(passed(a,s) for s in g)}/32，耗时为同卡 Adam 的 {metric(a,"ms",g)/metric("adam","ms",g):.3f} 倍。')
    (out / 'summary.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    target = Path('results')
    merge(target)
    summarize(target)
