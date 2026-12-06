#!/usr/bin/env python3
"""Frozen scalar-gate comparison. No optimization or feedback into gradients.

Run --stage calibrate, inspect frozen_thresholds.json, then --stage evaluate.
The latter refuses changes to the frozen protocol or this source file.
All evaluation traces are saved as packed per-seed alert arrays in NPZ files.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
METHODS = ['old_rms', 'current_rms_0.1', 'current_rms_0.25',
           'current_rms_0.5', 'current_rms_1', 'old_rms_opposition',
           'relative_drop', 'opposition_cosine', 'opposition_sign', 'directional_t',
           'old_rms_fixed_2.5']
TRACKS = ['isotropic_only', 'isotropic_and_rank1']


def read_protocol():
    return json.loads((ROOT/'protocol.json').read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def wilson(k, n, z=1.959963984540054):
    p=np.asarray(k,dtype=float)/n
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return np.maximum(0,center-half), np.minimum(1,center+half)


def event_stat(flags):
    k=int(np.count_nonzero(flags)); n=int(len(flags)); lo,hi=wilson(k,n)
    return dict(events=k, streams=n, frequency=k/n, wilson95=[float(lo),float(hi)])


def scenarios():
    cases=[]
    for cov in ['isotropic','rank1']:
        for snr in [.1,1.,10.]:
            cases.append(dict(name=f'iid_{cov}_snr{snr:g}',kind='iid',covariance=cov,snr=snr,zero_mean=False,null=True))
        cases.append(dict(name=f'zero_{cov}',kind='iid',covariance=cov,snr=None,zero_mean=True,null=True))
        for snr in [.1,1.,10.]:
            cases.append(dict(name=f'variance_jump_{cov}_snr{snr:g}',kind='variance_jump',covariance=cov,snr=snr,zero_mean=False,null=True))
    for cov in ['isotropic','rank1']:
        for angle in [90,135,180]:
            for snr in [.1,1.,10.]:
                cases.append(dict(name=f'rotation{angle}_{cov}_snr{snr:g}',kind='rotation',covariance=cov,snr=snr,zero_mean=False,null=False,angle=angle))
        for snr in [.1,1.,10.]:
            cases.append(dict(name=f'reversal_and_variance_{cov}_snr{snr:g}',kind='reversal_and_variance',covariance=cov,snr=snr,zero_mean=False,null=False,angle=180))
    return cases


def simulate(case, case_index, beta, seed_ids, split, protocol):
    """Outputs exogenous scores only; raw EMA and C never react to alarms."""
    dimension=protocol['dimension']
    effective_dimension=dimension if case['covariance']=='isotropic' else 2
    warmup=max(32,math.ceil(5/(1-beta)))
    event=warmup+128
    total=event+protocol['post_event_steps']
    count=len(seed_ids)
    means=np.zeros((total,effective_dimension))
    if not case['zero_mean']:
        means[:,0]=1
    if not case['null']:
        angle=np.deg2rad(case['angle'])
        means[event:,0]=np.cos(angle)
        means[event:,1]=np.sin(angle)
    energy=np.full(total, 1. if case['snr'] is None else 1/case['snr'])
    if case['kind'] in ['variance_jump','reversal_and_variance']:
        energy[event:]*=16
    grad=np.empty((total,count,effective_dimension))
    split_id=0 if split=='calibration' else 1
    scale=np.sqrt(energy/(dimension if case['covariance']=='isotropic' else 1))
    for j,seed in enumerate(seed_ids):
        rng=np.random.default_rng(np.random.SeedSequence([protocol['rng_namespace'],split_id,case_index,int(seed)]))
        if case['covariance']=='isotropic':
            grad[:,j,:]=rng.normal(size=(total,effective_dimension))*scale[:,None]+means
        else:
            grad[:,j,:]=means
            grad[:,j,0]+=rng.normal(size=total)*scale
    scores=np.zeros((total,count,9))
    t_alarm=np.zeros((total,count),dtype=bool)
    old_ascent=np.zeros((total,count),dtype=bool)
    new_ascent=np.zeros((total,count),dtype=bool)
    C=np.zeros(count); V=np.zeros(count); Vf=np.zeros((4,count))
    alphas=np.array([.1,.25,.5,1.])[:,None]
    m=np.zeros((count,effective_dimension))
    m_population=np.zeros(effective_dimension)
    expected_alignment=np.zeros(total)
    critical=float(student_t.ppf(.05/32,dimension-1))
    for n in range(total):
        g=grad[n]
        g2=np.einsum('ij,ij->i',g,g)
        if n:
            mass=-math.expm1(n*math.log(beta))
            ell=np.einsum('ij,ij->i',g,m)/mass
            old_ascent[n]=(m@means[n])<0
            mnorm=np.sqrt(np.einsum('ij,ij->i',m,m))
            x=np.divide(ell*mass,mnorm,out=np.zeros(count),where=mnorm>0)
            q=np.maximum(0,g2-x*x)
            # Exact q=0 cases have signed infinite T; zero numerator is 0.
            T=np.divide(x,np.sqrt(q/(dimension-1)),out=np.zeros(count),where=q>0)
            T[(q==0)&(x<0)]=-np.inf
            T[(q==0)&(x>0)]=np.inf
            t_alarm[n]=(T<critical)&(mnorm>0)
            if n==1:
                C=ell.copy()
            else:
                D=C-ell
                z=np.clip(D/np.sqrt(V+1e-24),-2,2)
                scores[n,:,0]=z
                Vf=(1-alphas)*Vf+alphas*D[None,:]**2
                scores[n,:,1:5]=np.clip(D[None,:]/np.sqrt(Vf+1e-24),-2,2).T
                scores[n,:,5]=np.where(ell<0,z,np.minimum(z,0))
                scores[n,:,6]=np.clip(2*D/(np.abs(C)+np.abs(ell)+1e-24),-2,2)
                cosine=np.divide(ell*mass,np.sqrt(g2)*mnorm+1e-24)
                scores[n,:,7]=np.clip(-2*cosine,0,2)
                scores[n,:,8]=np.where(ell<0,2.,-2.)
                V=beta*V+(1-beta)*D*D
                gamma=(1-beta*beta)/(-math.expm1((n+1)*math.log(beta)))
                C=C+gamma*(ell-C)
        m=beta*m+(1-beta)*g
        m_population=beta*m_population+(1-beta)*means[n]
        new_ascent[n]=(m@means[n])<0
        expected_alignment[n]=float(m_population@means[n])/(1-beta**(n+1))
    harmful=0
    for a in expected_alignment[event:]:
        if a < -1e-12:
            harmful+=1
        else:
            break
    meta=dict(case=case,beta=beta,dimension=dimension,effective_nonzero_coordinates=effective_dimension,
              warmup=warmup,event_step_zero_based=event,total_steps=total,
              expected_baseline_harmful_prefix_steps=harmful,
              first_expected_nonascending_step_after_event_one_based=harmful+1 if harmful else 1,
              directional_t_critical=critical)
    return scores,t_alarm,old_ascent,new_ascent,meta


def calibration_counts(scores, meta, thresholds):
    n=scores.shape[1]; h=np.array(thresholds)[None,:,None]
    S=np.zeros((9,len(thresholds),n)); hit_window=np.zeros_like(S,dtype=bool)
    total_counts=np.zeros((9,len(thresholds)),dtype=np.int64)
    w=meta['warmup']; e=meta['event_step_zero_based']
    for step in range(w,len(scores)):
        S=np.maximum(0,.5*S+scores[step].T[:,None,:]-.25)
        hit=S>h
        S[hit]=0
        total_counts+=hit.sum(-1)
        if e<=step<e+32:
            hit_window|=hit
    return hit_window.sum(-1),total_counts


def simulate_selected(scores, t_alarm, meta, thresholds_by_track):
    n=scores.shape[1]; total=len(scores); w=meta['warmup']
    thresholds=np.array(thresholds_by_track)[:,:,None]
    S=np.zeros((2,9,n))
    alarms=np.zeros((total,n,2,len(METHODS)),dtype=bool)
    legacy_S=np.zeros(n)
    for step in range(w,total):
        S=np.maximum(0,.5*S+scores[step].T[None,:,:]-.25)
        hit=S>thresholds
        S[hit]=0
        alarms[step,:,:,:9]=hit.transpose(2,0,1)
        alarms[step,:,:,9]=t_alarm[step,:,None]
        legacy_S=np.maximum(0,.5*legacy_S+scores[step,:,0]-.25)
        legacy_hit=legacy_S>2.5
        legacy_S[legacy_hit]=0
        alarms[step,:,:,10]=legacy_hit[:,None]
    return alarms


def calibrate(protocol):
    started=time.perf_counter(); seeds=np.arange(protocol['calibration_seeds']['start'],protocol['calibration_seeds']['start']+protocol['calibration_seeds']['count'])
    thresholds=protocol['threshold_grid']
    records=[]
    for beta in protocol['betas']:
        for ci,case in enumerate(scenarios()):
            if not case['null']:
                continue
            scores,ta,old,new,meta=simulate(case,ci,beta,seeds,'calibration',protocol)
            counts,pooled=calibration_counts(scores,meta,thresholds)
            lo,hi=wilson(counts,len(seeds))
            records.append(dict(case=case,beta=beta,events_first32=counts.tolist(),wilson95_upper=hi.tolist(),
                                pooled_alert_counts=pooled.tolist(),active_steps=meta['total_steps']-meta['warmup'],
                                directional_t_events_first32=int(ta[meta['event_step_zero_based']:meta['event_step_zero_based']+32].any(0).sum())))
            print(f"calibration beta={beta} {case['name']} complete",flush=True)
    chosen={}
    cap=np.array([3.5,3.5,3.5,2*math.sqrt(2)-.5,1.5,3.5,3.5,3.5,3.5])
    for beta in protocol['betas']:
        chosen[str(beta)]={}
        for track in TRACKS:
            relevant=[r for r in records if r['beta']==beta and (track!='isotropic_only' or r['case']['covariance']=='isotropic')]
            worst=np.max([np.array(r['wilson95_upper']) for r in relevant],axis=0)
            chosen[str(beta)][track]={}
            for j,name in enumerate(METHODS[:9]):
                passing=np.flatnonzero(worst[j]<=.05)
                if not len(passing):
                    raise AssertionError('Inactive threshold must pass calibration')
                ix=int(passing[0]); H=thresholds[ix]
                chosen[str(beta)][track][name]=dict(threshold=H,worst_calibration_wilson95_upper=float(worst[j,ix]),
                                                    inactive_by_score_bound=bool(H>=cap[j]-1e-14))
    report=dict(protocol_sha256=digest(ROOT/'protocol.json'),code_sha256=digest(__file__),seed_ids=seeds.tolist(),
                method_order=METHODS[:9],threshold_grid=thresholds,records=records,chosen=chosen,seconds=time.perf_counter()-started)
    write_json(ROOT/'calibration_results.json',report)
    write_json(ROOT/'frozen_thresholds.json',{k:report[k] for k in ['protocol_sha256','code_sha256','chosen']})
    print(json.dumps(dict(chosen=chosen,seconds=report['seconds'])),flush=True)


def metrics(alerts,old_ascent,new_ascent,meta):
    w,e=meta['warmup'],meta['event_step_zero_based']; k=meta['expected_baseline_harmful_prefix_steps']; n=alerts.shape[1]
    positions=np.arange(1,len(alerts)-e+1)[:,None]
    sentinel=len(alerts)+1
    delays=np.min(np.where(alerts[e:],positions,sentinel),axis=0)
    seen=delays<sentinel
    prefix=alerts[e:e+k].any(0) if k else np.zeros(n,dtype=bool)
    correct_direction_alarm=alerts[e:e+32]&~old_ascent[e:e+32]
    out=dict(first32=event_stat(alerts[e:e+32].any(0)),
             first32_alert_with_nonascending_old_population_direction=event_stat(correct_direction_alarm.any(0)),
             first32_any_old_population_ascent=event_stat(old_ascent[e:e+32].any(0)),
             first32_any_updated_population_ascent=event_stat(new_ascent[e:e+32].any(0)),
             timely=event_stat(prefix) if k else None,
             conditional_first_alert_median=float(np.median(delays[seen])) if seen.any() else None,
             conditional_timely_alert_median=float(np.median(delays[prefix])) if prefix.any() else None,
             first_alert_median_with_misses_at_infinity=float(np.median(delays)) if np.median(delays)<sentinel else None,
             postevent_missed_streams=int((~seen).sum()),
             pooled_alert_rate=float(alerts[w:].mean()),
             postwarmup_alert_count=int(alerts[w:].sum()),
             postevent_alerts_with_old_ascent=int((alerts[e:]&old_ascent[e:]).sum()),
             postevent_alerts_with_updated_ascent=int((alerts[e:]&new_ascent[e:]).sum()))
    return out


def evaluate(protocol):
    frozen=json.loads((ROOT/'frozen_thresholds.json').read_text())
    assert frozen['protocol_sha256']==digest(ROOT/'protocol.json'),'Protocol changed after freezing'
    assert frozen['code_sha256']==digest(__file__),'Code changed after freezing'
    started=time.perf_counter(); seeds=np.arange(protocol['evaluation_seeds']['start'],protocol['evaluation_seeds']['start']+protocol['evaluation_seeds']['count'])
    trace_dir=ROOT/'evaluation_traces'; trace_dir.mkdir(exist_ok=True)
    records=[]
    for beta in protocol['betas']:
        H=[[frozen['chosen'][str(beta)][track][name]['threshold'] for name in METHODS[:9]] for track in TRACKS]
        for ci,case in enumerate(scenarios()):
            scores,ta,old,new,meta=simulate(case,ci,beta,seeds,'evaluation',protocol)
            alerts=simulate_selected(scores,ta,meta,H)
            metrics_by_track={}
            for ti,track in enumerate(TRACKS):
                metrics_by_track[track]={}
                for mi,name in enumerate(METHODS):
                    metrics_by_track[track][name]=metrics(alerts[:,:,ti,mi],old,new,meta)
            file_name=f"beta{beta:g}_{case['name']}.npz"
            w=meta['warmup']
            np.savez_compressed(trace_dir/file_name,seeds=seeds,
                                alerts_packed=np.packbits(alerts[w:],axis=0),
                                old_population_ascent_packed=np.packbits(old[w:],axis=0),
                                updated_population_ascent_packed=np.packbits(new[w:],axis=0),
                                active_steps=np.array(len(alerts)-w),event_relative_index=np.array(meta['event_step_zero_based']-w),
                                thresholds=np.array(H),method_order=np.array(METHODS),track_order=np.array(TRACKS))
            records.append(dict(metadata=meta,metrics=metrics_by_track,trace_file='evaluation_traces/'+file_name))
            print(f"evaluation beta={beta} {case['name']} complete",flush=True)
    result=dict(purpose='Detector-only heldout evaluation; no optimization or learning-performance claim',
                protocol_sha256=frozen['protocol_sha256'],code_sha256=frozen['code_sha256'],
                numpy=np.__version__,seed_ids=seeds.tolist(),frozen_thresholds=frozen['chosen'],records=records,
                trace_format='unpackbits(alerts_packed,axis=0,count=active_steps) -> [time,seed,track,method]; time0=warmup; event_relative_index=128',
                seconds=time.perf_counter()-started)
    write_json(ROOT/'evaluation_results.json',result)
    print(f"evaluation complete, {result['seconds']:.2f}s",flush=True)


def selfcheck():
    # Baseline implementation uses an independent public-monitor path.
    import sys
    sys.path.insert(0,str(ROOT.parent/'rco_noise_design'))
    from monitor import CrossTimeMonitor
    rng=np.random.default_rng(190931)
    beta=.9; H=2.5; m=np.zeros(8); C=V=S=0.; detector=CrossTimeMonitor(beta,H,warmup=32)
    for n in range(250):
        g=rng.normal(size=8)
        obs=detector.observe(g,m,n)
        if n:
            ell=float(g@m)/(1-beta**n)
            if n==1:
                C=ell
            else:
                D=C-ell; z=np.clip(D/math.sqrt(V+1e-24),-2,2)
                S=max(0,.5*S+z-.25) if n>=32 else 0.
                alert=S>H
                if alert:S=0.
                assert obs['alert']==alert
                assert abs(obs['D']-D)<1e-11
                V=beta*V+(1-beta)*D*D
                C+=(1-beta*beta)/(1-beta**(n+1))*(ell-C)
        m=beta*m+(1-beta)*g
    print('Independent baseline recurrence/alert check passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['check','calibrate','evaluate'],required=True)
    args=parser.parse_args(); protocol=read_protocol()
    if args.stage=='check':selfcheck()
    elif args.stage=='calibrate':calibrate(protocol)
    else:evaluate(protocol)
