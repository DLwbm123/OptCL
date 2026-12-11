"""Recompute the CIFAR-100 two-task report from the small JSON files."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ('adam','hard','soft')
NAMES = {'adam':'Adam','hard':'硬投影','soft':'20% 谱预算'}


def read(name):
    return json.loads((ROOT/'results'/name).read_text())


def main():
    by_arm = {a:[] for a in ARMS}
    for old in (0,1):
        switch = read(f'prefix-{old}.json')['curve'][-1]
        for a in ARMS:
            r = read(f'{old}-{a}.json')
            assert r['switch'] == switch and len(r['curve']) == 15
            assert all(e['new']['n'] == e['old']['n'] == 2500 for e in r['curve'])
            end = r['curve'][-1]
            assert abs(r['forgetting'] - (switch['global_acc']-end['old']['global_acc'])) < 1e-7
            by_arm[a].append(dict(order=['A→B','B→A'][old],switch=switch['global_acc'],
                old=end['old']['global_acc'],new=end['new']['global_acc'],forget=r['forgetting'],
                combined=(end['old']['global_acc']+end['new']['global_acc'])/2,
                auc=r['new_auc'],masked0=switch['within_acc'],masked=end['old']['within_acc'],
                cross=end['old']['cross_pct'],ep1=r['curve'][0]['old']['global_acc'],
                ep5=r['curve'][4]['old']['global_acc'],active=sum(e['active'] for e in r['curve']),
                steps=sum(e['steps'] for e in r['curve'])))
    def value(a,k):
        return mean(r[k] for r in by_arm[a])
    soft_delta = {k:value('soft',k)-value('adam',k) for k in ('old','auc','new')}
    passed = (soft_delta['old']>=2 and min(soft_delta['new'],soft_delta['auc'])>=-1 and
              all(s['old']>a['old'] for s,a in zip(by_arm['soft'],by_arm['adam'])))
    lines = ['# CIFAR-100 两任务类增量快速实验','',
             f'同一 50+50 类别划分、两个顺序、一个初始化种子。100 类单头 Adam 的旧任务准确率从 '
             f'{value("adam","switch"):.2f}% 下降到 {value("adam","old"):.2f}%，平均遗忘 '
             f'{value("adam","forget"):.2f} 个百分点。谱预算{"通过" if passed else "未通过"}预定开发筛查。',
             '', '|顺序|方法|切换旧任务 %|第 1 轮旧任务 %|第 5 轮旧任务 %|末轮旧任务 %|遗忘 pp|末轮新任务 %|新任务轮均 %|末轮两任务均值 %|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i in range(2):
        for a in ARMS:
            r = by_arm[a][i]
            nums = [r[k] for k in ('switch','ep1','ep5','old','forget','new','auc','combined')]
            lines.append('|'+r['order']+'|'+NAMES[a]+'|'+'|'.join(f'{n:.2f}' for n in nums)+'|')
    lines += ['', '|方法|旧任务最终 %|新任务最终 %|两任务最终均值 %|比 Adam 旧任务差 pp|比 Adam 新任务差 pp|',
              '|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        lines.append(f'|{NAMES[a]}|{value(a,"old"):.2f}|{value(a,"new"):.2f}|{value(a,"combined"):.2f}|'
                     f'{value(a,"old")-value("adam","old"):+.2f}|{value(a,"new")-value("adam","new"):+.2f}|')
    lines += ['', '## 区分任务间竞争与旧类内部辨别', '',
              '两个诊断均在同一旧任务 decision 集和同一模型输出上计算。50 选 1 使用真实任务身份，仅用于定位错误。'
              '跨任务比例为所有旧输入中，100 类预测落入新 50 类的比例。不同类的排序、输出标度和偏置都可能造成这种现象。', '',
              '|顺序|方法|切换时旧 50 选 1 %|末轮旧 50 选 1 %|末轮旧 100 选 1 %|旧样本判为新类 %|执行投影步 / 第二阶段总步|',
              '|---|---|---:|---:|---:|---:|---:|']
    for i in range(2):
        for a in ARMS:
            r = by_arm[a][i]
            lines.append(f'|{r["order"]}|{NAMES[a]}|{r["masked0"]:.2f}|{r["masked"]:.2f}|{r["old"]:.2f}|{r["cross"]:.2f}|'
                         f'{r["active"]}/{r["steps"]}|')
    lines += ['', '两个任务的标签互不重叠，第二任务训练只见新类，100 类交叉熵仍包含旧类。此前 PACS 是共享标签的域增量。'
              '比较两组遗忘可以衡量这两个具体设置的难度差，无法将差异单独归给图像数据集、标签空间或训练配置。'
              '两种顺序和三个分支都使用开发留出集，官方测试集未读取。单一划分和种子没有独立重复。',
              '', '见 [冻结协议](protocol.md) 和 [逐轮原始数据](results/)。']
    names = read('class_names.json')
    for label,group in zip(('A','B'),read('split.json')['classes']):
        lines += ['', f'**{label} 组的 50 个细类**', '', ', '.join(names[i] for i in group)]
    (ROOT/'report_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
