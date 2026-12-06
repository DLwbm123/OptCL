#!/usr/bin/env python3
"""Isolated noise-versus-momentum-lag detector probe.

No optimizer is trained here and the momentum is NEVER reset. The two
noise estimators are compared with separately calibrated thresholds; all
evaluation seeds are distinct from calibration seeds. Hidden population
means/covariances are used only for diagnostics and the labelled oracle.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


THRESHOLDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.3, 3.45]
VARIANTS = ["innovation", "weighted_variance", "cross_time_u"]
BETAS = [0.9, 0.99]
SNRS = [0.1, 1.0, 10.0]


def scenarios():
    result = []
    for snr in SNRS:
        result.append(dict(name=f"iid_snr{snr:g}", kind="iid", snr=snr, covariance="isotropic", zero_mean=False))
    result.append(dict(name="zero_mean", kind="iid", snr=None, covariance="isotropic", zero_mean=True))
    for snr in SNRS:
        result.append(dict(name=f"rank1_snr{snr:g}", kind="iid", snr=snr, covariance="rank1", zero_mean=False))
    for snr in SNRS:
        result.append(dict(name=f"variance_jump_snr{snr:g}", kind="variance_jump", snr=snr, covariance="isotropic", zero_mean=False))
    for angle in (90, 135, 180):
        for snr in SNRS:
            result.append(dict(name=f"rotation{angle}_snr{snr:g}", kind="rotation", angle=angle, snr=snr,
                               covariance="isotropic", zero_mean=False))
    return result


def signals(case, d, total, event):
    mean = np.zeros((total, d), dtype=np.float64)
    if not case["zero_mean"]:
        mean[:, 0] = 1.0
    noise = np.full(total, 1.0 if case["snr"] is None else 1.0/case["snr"], dtype=np.float64)
    if case["kind"] == "rotation":
        angle = np.deg2rad(case["angle"])
        mean[event:, 0] = np.cos(angle)
        mean[event:, 1] = np.sin(angle)
    elif case["kind"] == "variance_jump":
        noise[event:] *= 16.0  # noise standard deviation times four
    return mean, noise


def simulate(case, case_index, beta, seed_ids, split, d=64, after=512):
    warmup = max(32, math.ceil(5/(1-beta)))
    event = warmup+128
    total = event+after
    means, noise_energy = signals(case, d, total, event)
    nseed = len(seed_ids)
    # Independent per-seed streams; variants see exactly the same gradients.
    split_id = 1701 if split == "calibration" else 2903
    normals = np.stack([np.random.default_rng(np.random.SeedSequence([split_id, case_index, seed])).normal(size=(total, d))
                        for seed in seed_ids], axis=1)
    if case["covariance"] == "rank1":
        normals[:, :, 1:] = 0.0
        normals *= np.sqrt(noise_energy)[:, None, None]
        shape_trace_sq = 1.0
        def quadratic_shape(x):
            return x[..., 0]**2
    else:
        normals *= np.sqrt(noise_energy/d)[:, None, None]
        shape_trace_sq = 1.0/d
        def quadratic_shape(x):
            return np.sum(x*x, axis=-1)/d
    gradients = normals+means[:, None, :]
    del normals

    m = np.zeros((nseed, d), dtype=np.float64)
    q = np.zeros(nseed, dtype=np.float64)
    r = np.zeros(nseed, dtype=np.float64)
    N_innovation = np.zeros(nseed, dtype=np.float64)
    V = {v: np.zeros(nseed, dtype=np.float64) for v in VARIANTS}
    m_population = np.zeros(d, dtype=np.float64)
    m_noise_trace = 0.0
    scores = {v: np.zeros((total, nseed), dtype=np.float64) for v in VARIANTS}
    scores["oracle"] = np.zeros((total, nseed), dtype=np.float64)
    direction_error = np.zeros((total, nseed), dtype=np.float64)
    baseline_ascent = np.zeros((total, nseed), dtype=bool)
    expected_alignment = np.zeros(total, dtype=np.float64)
    D_means = {v: np.zeros(total, dtype=np.float64) for v in [*VARIANTS, "oracle"]}
    N_means = {v: np.zeros(total, dtype=np.float64) for v in ["innovation", "weighted_variance"]}
    cross_signal_means = np.zeros(total,dtype=np.float64)

    for t in range(total):
        g = gradients[t]
        if t and beta > 0:
            correction = 1-beta**t
            h = m/correction
            nu = (1-beta)/(1+beta)*(1+beta**t)/(1-beta**t)
            h2 = np.sum(h*h, axis=1)
            gh = np.sum(g*h, axis=1)
            Ns = {"innovation":N_innovation}
            if t >= 2:
                Ns["weighted_variance"] = np.maximum(0, (q/correction-h2)/(1-nu))
            else:
                Ns["weighted_variance"] = np.zeros(nseed)

            for variant in VARIANTS:
                if variant == "cross_time_u":
                    if t >= 2:
                        cross_signal = (h2-r/(correction*correction))/(1-nu)
                        # Signed estimate: do not clamp the cross-time signal.
                        D = cross_signal-gh
                        cross_signal_means[t] = float(np.mean(cross_signal))
                    else:
                        D = np.zeros(nseed)
                else:
                    D = h2-gh-nu*Ns[variant]
                    if variant == "weighted_variance" and t < 2:
                        D = np.zeros_like(D)
                # Lagged V is used before updating it with this sample.
                scores[variant][t] = np.clip(D/np.sqrt(V[variant]+1e-24), -2.0, 2.0)
                D_means[variant][t] = float(np.mean(D))
                if variant in N_means:
                    N_means[variant][t] = float(np.mean(Ns[variant]))
                V[variant] = beta*V[variant]+(1-beta)*D*D

            # Exact Gaussian oracle: h and g are independent, with h's mean
            # and covariance tracked from the known hidden signal sequence.
            h_population = m_population/correction
            h_noise_trace = m_noise_trace/(correction*correction)
            oracle_D = h2-gh-h_noise_trace
            oracle_variance = (
                h_noise_trace*quadratic_shape(2*h_population-means[t])
                + 2*h_noise_trace*h_noise_trace*shape_trace_sq
                + noise_energy[t]*quadratic_shape(h_population)
                + noise_energy[t]*h_noise_trace*shape_trace_sq
            )
            scores["oracle"][t] = np.clip(oracle_D/math.sqrt(max(oracle_variance,1e-24)), -2.0, 2.0)
            D_means["oracle"][t] = float(np.mean(oracle_D))
            innovation = np.sum((g-h)**2, axis=1)/(1+nu)
            N_innovation = beta*N_innovation+(1-beta)*innovation

        # Ordinary EMA always runs; detector alerts never affect these arrays.
        m = beta*m+(1-beta)*g
        q = beta*q+(1-beta)*np.sum(g*g,axis=1)
        r = beta*beta*r+(1-beta)**2*np.sum(g*g,axis=1)
        m_population = beta*m_population+(1-beta)*means[t]
        m_noise_trace = beta*beta*m_noise_trace+(1-beta)**2*noise_energy[t]
        p = m/(1-beta**(t+1))
        expected_p = m_population/(1-beta**(t+1))
        direction_error[t] = np.sum((p-means[t])**2,axis=1)
        alignment = p@means[t]
        baseline_ascent[t] = alignment < 0
        expected_alignment[t] = float(expected_p@means[t])

    harmful_length = 0
    for alignment in expected_alignment[event:]:
        if alignment < -1e-12:
            harmful_length += 1
        else:
            break
    metadata = {"warmup":warmup,"event_step_zero_based":event,"total_steps":total,"after_steps":after,
                "expected_baseline_harmful_prefix_steps":harmful_length,
                "first_expected_nonascending_step_after_event_one_based":harmful_length+1 if harmful_length else 1,
                "baseline_direction_mse_postwarmup":float(direction_error[warmup:].mean()),
                "baseline_direction_mse_postevent":float(direction_error[event:].mean()),
                "baseline_population_ascent_fraction_postwarmup":float(baseline_ascent[warmup:].mean()),
                "baseline_population_ascent_fraction_first32_after_event":float(baseline_ascent[event:event+32].mean()),
                "mean_D_pre_event":{v:float(D_means[v][warmup:event].mean()) for v in D_means},
                "mean_D_first32_postevent":{v:float(D_means[v][event:event+32].mean()) for v in D_means},
                "mean_noise_estimate_pre_event":{v:float(N_means[v][warmup:event].mean()) for v in N_means},
                "mean_noise_estimate_first32_postevent":{v:float(N_means[v][event:event+32].mean()) for v in N_means},
                "mean_cross_time_signal_pre_event":float(cross_signal_means[warmup:event].mean()),
                "mean_cross_time_signal_first32_postevent":float(cross_signal_means[event:event+32].mean())}
    return scores, metadata


def alerts_for_thresholds(scores, thresholds, warmup):
    """Leaky one-sided score. S resets on alert; the underlying EMA does not."""
    total, nseed = scores.shape
    thresholds = np.asarray(thresholds,dtype=float)
    states = np.zeros((len(thresholds),nseed))
    alerts = np.zeros((len(thresholds),total,nseed),dtype=bool)
    for t in range(warmup,total):
        states = np.maximum(0, 0.5*states+scores[t][None,:]-0.25)
        hit = states > thresholds[:,None]
        alerts[:,t,:] = hit
        states[hit] = 0.0
    return alerts


def verify_math():
    """Independent weighted-pair identity and heteroscedastic null checks."""
    rng=np.random.default_rng(91571)
    maximum_error=0.0
    for beta in [0.1,0.9,0.99]:
        history=rng.normal(size=(23,7))
        m=np.zeros(7); r=0.0
        for i,g in enumerate(history,1):
            m=beta*m+(1-beta)*g
            r=beta*beta*r+(1-beta)**2*np.dot(g,g)
            if i>=2:
                weights=(1-beta)*beta**np.arange(i-1,-1,-1)
                gram=history[:i]@history[:i].T
                pairs=np.outer(weights,weights)
                np.fill_diagonal(pairs,0.0)
                explicit=float(np.sum(pairs*gram)/np.sum(pairs))
                mass=1-beta**i
                nu=(1-beta)/(1+beta)*(1+beta**i)/(1-beta**i)
                compact=float((np.dot(m,m)-r)/(mass*mass*(1-nu)))
                maximum_error=max(maximum_error,abs(explicit-compact))
    assert maximum_error<1e-10

    # Deliberately time-varying noise energy with an unchanged mean.
    nseed,d,n,beta=20000,8,20,0.9
    means=np.zeros(d);means[0]=1.0
    noise_energies=np.geomspace(0.01,100,n)
    m=np.zeros((nseed,d));q=np.zeros(nseed);r=np.zeros(nseed)
    for energy in noise_energies:
        g=means+math.sqrt(energy/d)*rng.normal(size=(nseed,d))
        g2=np.sum(g*g,axis=1)
        m=beta*m+(1-beta)*g
        q=beta*q+(1-beta)*g2
        r=beta*beta*r+(1-beta)**2*g2
    mass=1-beta**n
    nu=(1-beta)/(1+beta)*(1+beta**n)/(1-beta**n)
    h=m/mass;h2=np.sum(h*h,axis=1)
    current=means+math.sqrt(30/d)*rng.normal(size=(nseed,d))
    gh=np.sum(current*h,axis=1)
    cross_D=(h2-r/mass**2)/(1-nu)-gh
    Nhat=(q/mass-h2)/(1-nu)
    weighted_D=h2-gh-nu*Nhat
    normalized_weights=(1-beta)*beta**np.arange(n-1,-1,-1)/mass
    true_h_noise=float(np.sum(normalized_weights**2*noise_energies))
    weighted_noise=float(np.sum(normalized_weights*noise_energies))
    expected_weighted_D=(true_h_noise-nu*weighted_noise)/(1-nu)
    cross_se=float(np.std(cross_D,ddof=1)/np.sqrt(nseed))
    weighted_se=float(np.std(weighted_D,ddof=1)/np.sqrt(nseed))
    assert abs(float(np.mean(cross_D)))<5*cross_se
    assert abs(float(np.mean(weighted_D))-expected_weighted_D)<5*weighted_se

    zero_scores,meta=simulate(scenarios()[0],0,0.0,[999],"evaluation",d=4,after=8)
    assert all(not np.any(z) for z in zero_scores.values())
    return {"weighted_pair_identity_max_absolute_error":maximum_error,
            "heteroscedastic_common_mean_check":{"samples":nseed,"dimension":d,"history_steps":n,"beta":beta,
                "past_noise_energy_range":[float(noise_energies.min()),float(noise_energies.max())],
                "cross_time_D_mean":float(np.mean(cross_D)),"cross_time_D_mean_standard_error":cross_se,
                "cross_time_D_expected":0.0,"weighted_variance_D_mean":float(np.mean(weighted_D)),
                "weighted_variance_D_mean_standard_error":weighted_se,"weighted_variance_D_expected":expected_weighted_D},
            "beta_zero_detector_disabled":True,"passed":True}


def alert_metrics(alerts, metadata, seed_ids):
    w,e,total = metadata["warmup"],metadata["event_step_zero_based"],metadata["total_steps"]
    harmful = metadata["expected_baseline_harmful_prefix_steps"]
    delays=[]
    per_seed=[]
    for i,seed in enumerate(seed_ids):
        positions=np.flatnonzero(alerts[e:,i])
        first=int(positions[0]+1) if len(positions) else None
        if first is not None:
            delays.append(first)
        per_seed.append({"seed":seed,"postwarmup_relative_alert_steps_zero_based":np.flatnonzero(alerts[w:,i]).astype(int).tolist(),
                         "first_alert_after_event_delay_one_based":first,
                         "alert_in_natural_harmful_prefix":bool(alerts[e:e+harmful,i].any()) if harmful else None})
    return {"alerts_per1000_steps_postwarmup":float(1000*alerts[w:].mean()),
            "alerts_per1000_steps_pre_event":float(1000*alerts[w:e].mean()),
            "alerts_per1000_steps_postevent":float(1000*alerts[e:].mean()),
            "probability_any_alert_first16_after_event":float(alerts[e:e+16].any(0).mean()),
            "probability_any_alert_first32_after_event":float(alerts[e:e+32].any(0).mean()),
            "probability_alert_in_natural_harmful_prefix":float(alerts[e:e+harmful].any(0).mean()) if harmful else None,
            "probability_any_alert_postevent":float(alerts[e:].any(0).mean()),
            "median_delay_conditioned_on_alert":float(np.median(delays)) if delays else None,
            "mean_capped_delay_postevent":float(np.mean([r["first_alert_after_event_delay_one_based"] or (total-e+1) for r in per_seed])),
            "per_seed":per_seed}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="results.json")
    parser.add_argument("--seeds",type=int,default=32)
    args=parser.parse_args()
    started=time.perf_counter()
    cases=scenarios()
    nulls=[(i,c) for i,c in enumerate(cases) if c["kind"]!="rotation"]
    calibration_seeds=list(range(100,100+args.seeds))
    evaluation_seeds=list(range(200,200+args.seeds))
    output={"protocol":{"dimension":64,"betas":BETAS,"threshold_grid":THRESHOLDS,
                        "calibration_seed_ids":calibration_seeds,"evaluation_seed_ids":evaluation_seeds,
                        "calibration_target_max_condition_alert_rate":0.01,
                        "selection":"smallest feasible threshold; separately for each estimator and beta",
                        "noise_estimators":VARIANTS,"scalar_EW_decay":"same beta as momentum",
                        "gradient_momentum":"lagged, bias-corrected EMA; never reset",
                        "score":"innovation/weighted: D=||h||^2-g.h-nu*Nhat; cross_time_u: D=(||h||^2-r/w^2)/(1-nu)-g.h; z=clip(D/sqrt(V_previous+1e-24),-2,2)",
                        "cross_time_u":"r=beta^2*r_previous+(1-beta)^2*||g||^2; signed historical cross-gradient signal, no noise estimator",
                        "cusum":"S=max(0,0.5*S+z-0.25); alert S>threshold; on alert S=0",
                        "warmup":"max(32,ceil(5/(1-beta))); scalar statistics update but S is zero",
                        "event":"warmup+128; 512 subsequent steps",
                        "calibration_nulls":"IID isotropic, zero mean, rank1 noise, variance-only jumps",
                        "oracle":"exact Gaussian bias-removed ||h||^2-g.h score and its variance; NEVER used for threshold choice; cross_time_u is a different statistic under drift",
                        "scope":"detector only; no optimizer correction or network training; no test-set parameter selection"},
            "scenarios":cases,"calibration":{},"evaluation":[]}
    output["math_checks"]=verify_math()
    chosen={}
    for beta in BETAS:
        key=str(beta)
        rates={v:{} for v in VARIANTS}
        for case_index,case in nulls:
            scores,meta=simulate(case,case_index,beta,calibration_seeds,"calibration")
            for variant in VARIANTS:
                alerts=alerts_for_thresholds(scores[variant],THRESHOLDS,meta["warmup"])
                rates[variant][case["name"]]=alerts[:,meta["warmup"]:].mean(axis=(1,2)).tolist()
        output["calibration"][key]={}
        for variant in VARIANTS:
            worst=np.max(np.array(list(rates[variant].values())),axis=0)
            feasible=np.flatnonzero(worst<=0.01)
            threshold=THRESHOLDS[int(feasible[0])] if len(feasible) else None
            chosen[(beta,variant)]=threshold
            output["calibration"][key][variant]={"selected_threshold":threshold,
                "feasible":threshold is not None,"worst_condition_rates_by_threshold":worst.tolist(),
                "condition_rates_by_threshold":rates[variant]}
            print(json.dumps({"stage":"calibrated","beta":beta,"variant":variant,"threshold":threshold,
                              "worst_rate":None if threshold is None else float(worst[THRESHOLDS.index(threshold)])}),flush=True)
    # All thresholds are frozen above, before any evaluation gradients are drawn.
    for beta in BETAS:
        for case_index,case in enumerate(cases):
            scores,meta=simulate(case,case_index,beta,evaluation_seeds,"evaluation")
            row={"beta":beta,"scenario":case,"baseline_and_scale_diagnostics":meta,"detectors":{}}
            for variant in VARIANTS:
                threshold=chosen[(beta,variant)]
                if threshold is None:
                    row["detectors"][variant]={"status":"no_feasible_calibration"}
                    continue
                alert=alerts_for_thresholds(scores[variant],[threshold],meta["warmup"])[0]
                oracle=alerts_for_thresholds(scores["oracle"],[threshold],meta["warmup"])[0]
                row["detectors"][variant]={"threshold":threshold,"empirical":alert_metrics(alert,meta,evaluation_seeds),
                                           "oracle_same_threshold":alert_metrics(oracle,meta,evaluation_seeds)}
            output["evaluation"].append(row)
        print(json.dumps({"stage":"evaluated","beta":beta,"scenarios":len(cases)}),flush=True)
    output["elapsed_seconds"]=time.perf_counter()-started
    output["environment"]={"numpy":np.__version__,"dtype":"float64","device":"CPU","BLAS_threads":1}
    output_path=Path(args.output)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"stage":"done","seconds":output["elapsed_seconds"],"output":str(output_path)}),flush=True)


if __name__=="__main__":
    main()
