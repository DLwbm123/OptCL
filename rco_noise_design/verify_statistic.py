#!/usr/bin/env python3
"""Reproduce scalar-estimator checks; no trained optimizer performance claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def temporal_weights(beta: float, n: int):
    if not 0 < beta < 1 or n < 2:
        raise ValueError("cross-time statistic requires 0 < beta < 1 and n >= 2")
    c = (1-beta) * beta ** np.arange(n-1, -1, -1)
    mass = c.sum()
    p = c / mass
    return c, p, mass, float(c@c), float(p@p)


def gaussian_u_variance(p, old_mean, new_mean, past_cov_diagonal, current_cov_diagonal):
    nu = float(p@p)
    b = p * (1-p) / (1-nu)
    ell = 2*b[:, None]*old_mean - p[:, None]*new_mean
    linear_old = np.sum(ell*ell*past_cov_diagonal)
    linear_current = np.sum(old_mean*old_mean*current_cov_diagonal)
    pair_weights = np.outer(p, p)/(1-nu)
    np.fill_diagonal(pair_weights, 0.)
    covariance_traces = past_cov_diagonal @ past_cov_diagonal.T
    quadratic_history = 2*np.sum(pair_weights**2 * covariance_traces)
    quadratic_current = np.sum(p*p*(past_cov_diagonal @ current_cov_diagonal))
    return float(linear_old+linear_current+quadratic_history+quadratic_current)


def check_compression(beta, n, seed):
    rng = np.random.default_rng(seed)
    gradients = rng.normal(size=(n, 5))
    m = np.zeros(5)
    r = mass = sqmass = 0.
    recursive_signal = 0.
    for count, g in enumerate(gradients, start=1):
        alignment = float(g@m)/mass if mass else 0.
        if count >= 2:
            gain = (1-beta*beta)/(1-beta**count)
            recursive_signal = (1-gain)*recursive_signal+gain*alignment
        m = beta*m + (1-beta)*g
        r = beta*beta*r + (1-beta)**2*float(g@g)
        mass = beta*mass + 1-beta
        sqmass = beta*beta*sqmass + (1-beta)**2
    online = (m@m-r)/(mass*mass-sqmass)
    _, p, _, _, nu = temporal_weights(beta, n)
    explicit = sum(p[i]*p[j]*float(gradients[i]@gradients[j])
                   for i in range(n) for j in range(n) if i != j)/(1-nu)
    error = abs(float(online-explicit))
    recurrence_error = abs(float(recursive_signal-explicit))
    if max(error,recurrence_error) > 1e-11:
        raise AssertionError(f"compression mismatch: {error}")
    return {"online_signal":float(online),"explicit_pair_sum":float(explicit),"absolute_error":error,
            "direct_scalar_recurrence_signal":float(recursive_signal),"direct_recurrence_error":recurrence_error}


def run_case(name, old_mean, new_mean, past_cov, current_cov, beta, trials, seed):
    n, dim = past_cov.shape
    _, p, _, _, nu = temporal_weights(beta, n)
    rng = np.random.default_rng(seed)
    sums = np.zeros(4)
    squares = np.zeros(4)
    signed_negative = 0
    for start in range(0, trials, 4000):
        k = min(4000, trials-start)
        old = old_mean + rng.standard_normal((k,n,dim))*np.sqrt(past_cov)[None,:,:]
        current = new_mean + rng.standard_normal((k,dim))*np.sqrt(current_cov)
        h = np.einsum("knd,n->kd",old,p)
        norms = np.sum(old*old,axis=2)
        qbar = norms@p
        rbar = norms@(p*p)
        hnorm = np.sum(h*h,axis=1)
        alignment = np.sum(current*h,axis=1)
        cross_signal = (hnorm-rbar)/(1-nu)
        u_score = cross_signal-alignment
        bessel = (hnorm-nu*qbar)/(1-nu)-alignment
        naive = hnorm-alignment
        values = np.stack([u_score,bessel,naive,cross_signal],axis=1)
        sums += values.sum(0)
        squares += np.sum(values*values,axis=0)
        signed_negative += np.count_nonzero(cross_signal<0)
    means = sums/trials
    variances = (squares-trials*means*means)/(trials-1)
    se = np.sqrt(variances/trials)
    shift = float(old_mean@old_mean-new_mean@old_mean)
    noise_traces = past_cov.sum(axis=1)
    bessel_bias = float((np.sum(p*p*noise_traces)-nu*np.sum(p*noise_traces))/(1-nu))
    expectations = [shift,shift+bessel_bias,shift+float(np.sum(p*p*noise_traces)),float(old_mean@old_mean)]
    labels = ["cross_time_D","bessel_D","naive_D","cross_time_signal"]
    stats = {}
    for i,label in enumerate(labels):
        stats[label] = {"mean":float(means[i]),"variance":float(variances[i]),
                        "monte_carlo_se_of_mean":float(se[i]),"theoretical_mean":expectations[i],
                        "mean_error_in_mc_se":float((means[i]-expectations[i])/se[i])}
        if abs(means[i]-expectations[i]) > 5*se[i]+1e-10:
            raise AssertionError(f"{name}/{label}: mean differs by more than 5 Monte Carlo SE")
    stats["cross_time_D"]["gaussian_oracle_variance"] = gaussian_u_variance(p,old_mean,new_mean,past_cov,current_cov)
    return {"case":name,"seed":seed,"trials":trials,"history_length":n,"dimension":dim,
            "beta":beta,"nu":nu,"old_mean":old_mean.tolist(),"new_mean":new_mean.tolist(),
            "past_covariance_diagonals":past_cov.tolist(),"current_covariance_diagonal":current_cov.tolist(),
            "stats":stats,"fraction_negative_signed_signal":signed_negative/trials}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=80000)
    parser.add_argument("--seed",type=int,default=20261206)
    parser.add_argument("--output",default="statistic_verification.json")
    args = parser.parse_args()
    beta,n=.9,20
    old = np.array([.3,-.5,.1,.7,-.4])
    covariance = np.array([.01,.03,.2,1.,4.])
    past = np.tile(covariance,(n,1))
    cases = [
        ("constant_mean_anisotropic",old,old,past,covariance),
        ("mean_reversal",old,-old,past,covariance),
        ("orthogonal_mean_change",old,np.array([.5,.3,0.,.4,.7]),past,covariance),
        ("fixed_mean_heteroscedastic_jump",np.array([.5]),np.array([.5]),
         np.r_[np.ones(15),np.full(5,9.)][:,None],np.array([9.])),
    ]
    result = {"purpose":"validate estimator identities under stated exogenous gradient models; not optimizer learning performance",
              "numpy":np.__version__,"compression":check_compression(beta,n,args.seed+101),
              "cases":[run_case(*case,beta,args.trials,args.seed+i) for i,case in enumerate(cases)]}
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"compression_error":result["compression"]["absolute_error"],
                      "cases":[{"name":r["case"],"U_mean":r["stats"]["cross_time_D"]["mean"],
                                "U_theory":r["stats"]["cross_time_D"]["theoretical_mean"],
                                "Bessel_mean":r["stats"]["bessel_D"]["mean"],
                                "Bessel_theory":r["stats"]["bessel_D"]["theoretical_mean"]} for r in result["cases"]]}))


if __name__ == "__main__":
    main()
