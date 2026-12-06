"""Export heldout metrics; does not select a new method or threshold."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parent
x=json.loads((ROOT/'evaluation_results.json').read_text())
rows=[]
for r in x['records']:
    meta=r['metadata']; case=meta['case']; beta=meta['beta']
    for track,methods in r['metrics'].items():
        for name,m in methods.items():
            selected=x['frozen_thresholds'][str(beta)][track].get(name,{})
            h=selected.get('threshold',2.5 if name=='old_rms_fixed_2.5' else meta['directional_t_critical'])
            f=m['first32']; t=m['timely']
            row=dict(beta=beta,case=case['name'],null=case['null'],covariance=case['covariance'],snr=case['snr'],
                     track=track,method=name,threshold=h,inactive=selected.get('inactive_by_score_bound',False),
                     first32_events=f['events'],streams=f['streams'],first32_frequency=f['frequency'],
                     first32_lower95=f['wilson95'][0],first32_upper95=f['wilson95'][1],
                     harmful_prefix_steps=meta['expected_baseline_harmful_prefix_steps'],
                     timely_events=t['events'] if t else None,timely_frequency=t['frequency'] if t else None,
                     timely_lower95=t['wilson95'][0] if t else None,timely_upper95=t['wilson95'][1] if t else None,
                     conditional_timely_delay=m['conditional_timely_alert_median'],
                     false_direction_first32_events=m['first32_alert_with_nonascending_old_population_direction']['events'],
                     old_population_ascent_first32_events=m['first32_any_old_population_ascent']['events'],
                     new_population_ascent_first32_events=m['first32_any_updated_population_ascent']['events'],
                     pooled_alert_rate=m['pooled_alert_rate'])
            rows.append(row)
with (ROOT/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

worst=[]
for beta in [.9,.99]:
    for track in ['isotropic_only','isotropic_and_rank1']:
        for method in r['metrics'][track]:
            eligible=[z for z in rows if z['beta']==beta and z['track']==track and z['method']==method and z['null']
                      and (track!='isotropic_only' or z['covariance']=='isotropic')]
            best=max(eligible,key=lambda z:z['first32_frequency'])
            worst.append({k:best[k] for k in ['beta','track','method','case','threshold','inactive','first32_events','streams','first32_frequency','first32_lower95','first32_upper95']})
with (ROOT/'worst_null_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(worst[0]));writer.writeheader();writer.writerows(worst)

lines=['# Heldout gate study: compact results','','All counts below have 1,024 independent evaluation seeds per case. Thresholds were frozen after 512 separate calibration seeds; evaluation was run once. No optimizer was trained.','',
       '## Beta 0.9, SNR 1, isotropic noise','','| Track | Method | Threshold | Variance-only first32 alarms | Reversal timely alerts (first6) | Timely delay median |',
       '| --- | --- | ---: | ---: | ---: | ---: |']
for track in ['isotropic_only','isotropic_and_rank1']:
    for method in ['old_rms_fixed_2.5','old_rms','current_rms_0.25','relative_drop','opposition_cosine','directional_t']:
        a=next(z for z in rows if z['beta']==.9 and z['track']==track and z['method']==method and z['case']=='variance_jump_isotropic_snr1')
        b=next(z for z in rows if z['beta']==.9 and z['track']==track and z['method']==method and z['case']=='rotation180_isotropic_snr1')
        lines.append(f"| {track} | {method} | {a['threshold']:.6g} | {a['first32_events']}/1024 | {b['timely_events']}/1024 | {b['conditional_timely_delay']} |")
lines += ['', '## Interpretation', '',
          '- Recalibrating RMS-based thresholds reduces false events but destroys beta0.9 timely reversal detection in this test.',
          '- Relative-drop preserves 1018/1024 timely alerts under isotropic calibration; its heldout worst isotropic null is 40/1024 (Wilson95 upper 5.275%), so it does not empirically certify an upper bound below5%. Full stress calibration makes its isotropic reversal sensitivity139/1024.',
          '- Cosine and directional-t achieve1024/1024 timely alerts and0/1024 variance-jump alarms in the focal isotropic SNR1 cases, but each triggers1024/1024 under the rank-one variance-only SNR1 stress case. A general-noise claim is false.',
          '- Full rank-one calibration disables the cosine gate. Current-RMS alpha1 is also selected at a mathematically inactive threshold. Inactivity is not success.',
          '- Directional-t is fixed, not fitted; its conditional isotropic theorem must not be extended to anisotropic noise or to all changing-mean scenarios.',
          '- Pure variance changes may themselves put momentum on a population-ascent direction. Files separately record alerts while the old reference is still a descent direction.',
          '- All reported Wilson intervals are marginal per case, not simultaneous across the scenario family. All 11 methods remain visible, with no post-evaluation method selection.', '',
          '## Reproduction and traces', '',
          'Run `python study.py --stage check`, `python study.py --stage calibrate`, then `python study.py --stage evaluate`, then `python summarize.py`. Do not overwrite the supplied frozen results if preserving this run. The evaluator verifies the frozen source/protocol hashes.', '',
          '`evaluation_traces/*.npz` contains every heldout seed and all alarms, packed along time. Decode with `np.unpackbits(z["alerts_packed"],axis=0,count=int(z["active_steps"]))`; array axes are time, seed, calibration track, method. Time0 is the monitor warmup endpoint, event time is128. Method and track orders are inside each NPZ. Population ascent flags are also packed.', '',
          'Full per-case confidence intervals and timely metrics are in `summary.csv`; worst declared-null cases are in `worst_null_summary.csv`. `calibration_results.json` retains all calibration counts across the threshold grid.']
(ROOT/'study_summary.md').write_text('\n'.join(lines)+'\n')
print('Wrote summary.csv, worst_null_summary.csv, study_summary.md')
