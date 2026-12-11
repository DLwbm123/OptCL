"""Summarize class-incremental performance on the saved decision curves."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'results'
LABEL = {'adam':'Adam','hard':'硬投影','soft':'20% 谱预算'}


def read(name):
    return json.loads((RAW/name).read_text())


def main():
    classes = read('split.json')['classes']
    assert len(classes)==10 and all(len(g)==10 for g in classes) and sorted(sum(classes,[]))==list(range(100))
    lines = ['# CIFAR-100 每任务 10 类','',
             '100 个细类固定随机分成 T1–T10，任务互不重叠。T1、T2 的类别 ID 为 '
             f'{classes[0]}、{classes[1]}。所有分组见 [split.json](results/split.json)。',
             '', '## 前两个任务的配对结果', '',
             '每个顺序第一任务用 Adam 训练；在同一检查点分三支。主评估只提供已见类别，不提供任务身份。'
             '随机留出的 decision 每个任务 500 张。切换列分别给出旧任务 10 选 1 和同一检查点的 20 选 1；'
             '以下遗忘差统一以切换前的 20 选 1 为参照。', '',
             '|顺序|方法|切换 10/20 选 1|第 1 轮旧 20 选 1|末轮旧 20 选 1|旧任务遗忘 pp|末轮新 20 选 1|新任务轮均|末轮两任务均值|末轮旧 10 选 1|旧输入判为新类 %|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    stats = {a:[] for a in LABEL}
    for old in (0,1):
        for arm,label in LABEL.items():
            r = read(f'{old}-{arm}.json')
            curve = r['curve']
            assert len(curve)==15 and all(e['old']['n']==e['new']['n']==500 for e in curve)
            start = r['fixed20']['seen']
            before = r['switch']['seen']
            a,b = curve[-1]['old'],curve[-1]['new']
            drop = start-a['seen']
            auc = mean(e['new']['seen'] for e in curve)
            stats[arm].append(dict(old=a['seen'],new=b['seen'],forget=drop,auc=auc,masked=a['task'],cross=a['cross']))
            lines.append(f'|{["T1→T2","T2→T1"][old]}|{label}|{before:.2f}/{start:.2f}|{curve[0]["old"]["seen"]:.2f}|'
                         f'{a["seen"]:.2f}|{drop:.2f}|{b["seen"]:.2f}|{auc:.2f}|{(a["seen"]+b["seen"])/2:.2f}|{a["task"]:.2f}|{a["cross"]:.2f}|')
    av = {arm:{k:mean(r[k] for r in rows) for k in rows[0]} for arm,rows in stats.items()}
    lines += ['', f'双顺序 Adam 平均遗忘 {av["adam"]["forget"]:.2f} pp，末轮旧任务准确率 {av["adam"]["old"]:.2f}%，'
              f'只在旧任务 10 类中选择则为 {av["adam"]["masked"]:.2f}%，平均 {av["adam"]["cross"]:.2f}% 的旧输入被分到新类。'
              '已知真实任务的 10 类结果只用于诊断；训练始终用 100 类交叉熵。',
              '', '|相对 Adam 的双顺序平均差（pp）|旧任务最终|新任务最终|新任务轮均|',
              '|---|---:|---:|---:|']
    for arm in ('hard','soft'):
        vals = [av[arm][k]-av['adam'][k] for k in ('old','new','auc')]
        lines.append('|'+LABEL[arm]+'|'+'|'.join(f'{v:+.2f}' for v in vals)+'|')
    first = read('0-adam.json')
    matrix = [[first['switch']], [first['curve'][-1]['old'], first['curve'][-1]['new']],*read('continuation.json')]
    assert [len(row) for row in matrix]==list(range(1,11))
    lines += ['', '## T1→T10 原序的 Adam', '',
              '同一条前两任务 Adam 分支继续学 T3 到 T10。每行使用该阶段所有已见类作为候选，单位 %。'
              '任务从左到右按引入先后排列。', '',
              '|已学任务数|已见任务均值|'+'|'.join(f'T{i}' for i in range(1,11))+'|',
              '|---:|---:|'+'---:|'*10]
    for stage,row in enumerate(matrix,1):
        vals = [x['seen'] for x in row]
        lines.append(f'|{stage}|{mean(vals):.2f}|'+'|'.join([f'{v:.2f}' for v in vals]+['—']*(10-stage))+'|')
    old_drops = [max(row[i]['seen'] for row in matrix[i:])-matrix[-1][i]['seen'] for i in range(9)]
    lines += ['', f'末阶段前九个任务从各自历史最高已见类准确率到最终的平均跌幅为 {mean(old_drops):.2f} pp。'
              f'同一最终模型按各任务已知身份进行 10 选 1 的平均准确率为 {mean(r["task"] for r in matrix[-1]):.2f}%。',
              '', '一个模型种子、一个类别排列；前两个任务有正反两个顺序，全十任务只跑正序 Adam。域增量 PACS 共用标签，'
              'CIFAR-100 此处为类别增量；这两种设置的数字不用于归因数据集本身。正式测试集封存。'
              '复现见 [协议](protocol.md)，逐轮与逐任务结果见 [results](results/)。']
    names = json.loads((ROOT.parent/'cifar100_two_task_v21/results/class_names.json').read_text())
    lines += ['', '## 十个任务分别包含哪些细类', '', '|任务|10 个类别|','|---|---|']
    for i,group in enumerate(classes,1):
        lines.append(f'|T{i}|'+', '.join(names[j] for j in group)+'|')
    (ROOT/'report_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
