# Heldout gate study: compact results

All counts below have 1,024 independent evaluation seeds per case. Thresholds were frozen after 512 separate calibration seeds; evaluation was run once. No optimizer was trained.

## Beta 0.9, SNR 1, isotropic noise

| Track | Method | Threshold | Variance-only first32 alarms | Reversal timely alerts (first6) | Timely delay median |
| --- | --- | ---: | ---: | ---: | ---: |
| isotropic_only | old_rms_fixed_2.5 | 2.5 | 335/1024 | 975/1024 | 2.0 |
| isotropic_only | old_rms | 3.1 | 14/1024 | 18/1024 | 2.0 |
| isotropic_only | current_rms_0.25 | 2.55 | 16/1024 | 20/1024 | 1.0 |
| isotropic_only | relative_drop | 3.3 | 0/1024 | 1018/1024 | 5.0 |
| isotropic_only | opposition_cosine | 0.55 | 0/1024 | 1024/1024 | 1.0 |
| isotropic_only | directional_t | -3.07348 | 0/1024 | 1024/1024 | 1.0 |
| isotropic_and_rank1 | old_rms_fixed_2.5 | 2.5 | 335/1024 | 975/1024 | 2.0 |
| isotropic_and_rank1 | old_rms | 3.1 | 14/1024 | 18/1024 | 2.0 |
| isotropic_and_rank1 | current_rms_0.25 | 2.55 | 16/1024 | 20/1024 | 1.0 |
| isotropic_and_rank1 | relative_drop | 3.4 | 0/1024 | 139/1024 | 6.0 |
| isotropic_and_rank1 | opposition_cosine | 3.5 | 0/1024 | 0/1024 | None |
| isotropic_and_rank1 | directional_t | -3.07348 | 0/1024 | 1024/1024 | 1.0 |

## Interpretation

- Recalibrating RMS-based thresholds reduces false events but destroys beta0.9 timely reversal detection in this test.
- Relative-drop preserves 1018/1024 timely alerts under isotropic calibration; its heldout worst isotropic null is 40/1024 (Wilson95 upper 5.275%), so it does not empirically certify an upper bound below5%. Full stress calibration makes its isotropic reversal sensitivity139/1024.
- Cosine and directional-t achieve1024/1024 timely alerts and0/1024 variance-jump alarms in the focal isotropic SNR1 cases, but each triggers1024/1024 under the rank-one variance-only SNR1 stress case. A general-noise claim is false.
- Full rank-one calibration disables the cosine gate. Current-RMS alpha1 is also selected at a mathematically inactive threshold. Inactivity is not success.
- Directional-t is fixed, not fitted; its conditional isotropic theorem must not be extended to anisotropic noise or to all changing-mean scenarios.
- Pure variance changes may themselves put momentum on a population-ascent direction. Files separately record alerts while the old reference is still a descent direction.
- All reported Wilson intervals are marginal per case, not simultaneous across the scenario family. All 11 methods remain visible, with no post-evaluation method selection.

## Reproduction and traces

Run `python study.py --stage check`, `python study.py --stage calibrate`, then `python study.py --stage evaluate`, then `python summarize.py`. Do not overwrite the supplied frozen results if preserving this run. The evaluator verifies the frozen source/protocol hashes.

`evaluation_traces/*.npz` contains every heldout seed and all alarms, packed along time. Decode with `np.unpackbits(z["alerts_packed"],axis=0,count=int(z["active_steps"]))`; array axes are time, seed, calibration track, method. Time0 is the monitor warmup endpoint, event time is128. Method and track orders are inside each NPZ. Population ascent flags are also packed.

Full per-case confidence intervals and timely metrics are in `summary.csv`; worst declared-null cases are in `worst_null_summary.csv`. `calibration_results.json` retains all calibration counts across the threshold grid.
