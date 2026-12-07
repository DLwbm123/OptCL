"""Compact delivery tables from the completed, frozen experiment."""
from pathlib import Path
import numpy as np
import pandas as pd
from report import interval


def main():
    out=Path('results')
    oracle=pd.read_csv(out/'oracle_diagonal.csv.gz')
    by=oracle.groupby(['case','seed']).delta.mean()
    pd.DataFrame([[k,len(g),*interval(g)] for k,g in by.groupby(level=0)],
                 columns=['case','worlds','full_minus_diag','lo','hi']).to_csv(out/'oracle_summary.csv',index=False)
    d=pd.read_csv(out/'steps.csv.gz',usecols=['seed','case','condition','b','state','arm','norm_gain','raw_gain','old_cost','pred_risk','norm','failure','solve_update_ms'])
    assert d.seed.nunique()==384
    grouped=d.groupby(['case','state','arm']).agg(rows=('seed','size'),fallbacks=('failure','sum'),max_norm=('norm','max'))
    grouped.to_csv(out/'numerics.csv')
    c=pd.read_csv(out/'cost.csv')
    median=c[c.rep>0].groupby('arm')[['history_ms','observation_ms','host_stats_solve_and_transfer_ms','cold_step_ms','persistent_numeric_bytes','peak_cuda_increment_bytes','hvp_calls']].median()
    median.to_csv(out/'cost_summary.csv')
    d=d[(d.case=='main')&(d.b==.02)&(d.state=='old')]
    for metric in ('raw_gain','norm_gain','old_cost'):
        tab=d.groupby(['seed','arm'])[metric].mean().unstack()
        rows=[[arm,*interval(tab['full']-tab[arm])] for arm in tab]
        pd.DataFrame(rows,columns=['reference','full_minus_reference','lo','hi']).to_csv(out/('main_'+metric+'.csv'),index=False)
    print((out/'oracle_summary.csv').read_text())

if __name__=='__main__':
    main()
