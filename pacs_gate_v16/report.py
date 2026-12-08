"""Summarize the archived trajectories, including incomplete cohorts."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

def main():
    out=Path('results')
    rows=[]
    for p in sorted(out.glob('*.json')):
        obj=json.loads(p.read_text())
        if isinstance(obj,dict) and 'curve' in obj:
            rows.append(obj)
    fields=['id','stage','seed','arm','cl','mult','order','ap','af','old','new','auc',
            'train_s','wall_s','state_bytes','cl_bytes','peak_bytes','concurrent_samples','timing_samples','slots']
    with (out/'trajectories.csv').open('w') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore'); w.writeheader();w.writerows(rows)
    confirm=[r for r in rows if r['stage']=='confirm']
    decision=out/'gate.json'
    lines=['# 两域 PACS 有效性实验','',
           f'校准完成 {sum(r["stage"]=="cal" for r in rows)}/24，独立确认完成 {len(confirm)}/48。']
    if decision.exists():
        gate=json.loads(decision.read_text())
        lines.append('通过预注册门槛。' if gate['passed'] else '未通过预注册门槛。')
        lines.append('未通过项为 '+', '.join(k for k,v in gate['checks'].items() if not v) if not gate['passed'] else '')
        lines.append('');lines.append('OptCL 相对 FOGO 的平均 AF 改善为 %.3f 个百分点，95%% 区间下界 %.3f。AP 差 %.3f，区间下界 %.3f。配对训练时间比 %.3f，最大持久状态比 %.3f。'%tuple(gate['metrics'][k] for k in ['af_gain','af_lower','ap_delta','ap_lower','time_ratio','state_ratio']))
    else: lines.append('完整判定尚未形成。')
    if confirm:
        lines+=['','|优化器|轨迹|AP|AF|旧域学完|新域最终|新域 AUC|训练秒数|持久 MB|峰值 MB|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ('adam','muon','fogo','optcl'):
            group=[r for r in confirm if r['arm']==arm]
            if not group: continue
            measures=[np.mean([r[k] for r in group]) for k in ['ap','af','old','new','auc','train_s']]
            measures += [max(r[k] for r in group)/1e6 for k in ['state_bytes','peak_bytes']]
            lines.append('|'+arm+'|'+str(len(group))+'|'+''.join(f'{v:.2f}|' for v in measures))
        for idx,name in enumerate(('old','new')):
            fig,ax=plt.subplots(figsize=(6,3.5))
            for arm in ('adam','muon','fogo','optcl'):
                series=[[e['acc'][idx] for e in r['curve'] if e['domain']==1] for r in confirm if r['arm']==arm]
                if series: ax.plot(range(1,16),np.mean(series,axis=0),label=arm)
            ax.set(xlabel='Epoch on second domain',ylabel=f'{name.capitalize()} domain accuracy (%)')
            ax.legend();fig.tight_layout();fig.savefig(out/f'curve_{name}.png',dpi=150);plt.close(fig)
    if len(confirm)==48:
        paired={(r['seed'],tuple(r['order']),r['arm']):r for r in confirm}
        with (out/'paired.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['contrast','mean_pp','ci95_low','ci95_high','paired_seeds'])
            for metric,sign in [('af',-1),('ap',1)]:
                diffs=[]
                for seed in sorted({r['seed'] for r in confirm}):
                    values=[sign*(r[metric]-paired[seed,tuple(r['order']),'fogo'][metric])
                            for r in confirm if r['seed']==seed and r['arm']=='optcl']
                    diffs.append(np.mean(values))
                margin=t.ppf(.975,len(diffs)-1)*np.std(diffs,ddof=1)/np.sqrt(len(diffs))
                w.writerow([metric,np.mean(diffs),np.mean(diffs)-margin,np.mean(diffs)+margin,len(diffs)])
    table=out/'main_table.json'
    if table.exists():
        records=json.loads(table.read_text())
        with (out/'main_table.csv').open('w') as f:
            w=csv.DictWriter(f,records[0]); w.writeheader();w.writerows(records)
        lines+=['','四域 EWC 与 DER++ 主表共完成 120 条轨迹，见 main_table.csv。']
    elif any(r['stage']=='table' for r in rows):
        lines+=['',f'四域主表完成 {sum(r["stage"]=="table" for r in rows)}/120，主表未完成。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__': main()
