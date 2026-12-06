"""Plot the focal heldout result and the unrecalibrated covariance stress test."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / 'evaluation_results.json').read_text())
methods = ['old_rms_fixed_2.5', 'old_rms', 'current_rms_0.25',
           'relative_drop', 'opposition_cosine', 'directional_t']
labels = ['Original gate', 'Recalibrated RMS', 'Current RMS (0.25)',
          'Relative support drop', 'Opposition cosine', 'Directional t']
colors = ['#b64c4a', '#78828a', '#b4864b', '#5173a3', '#368b78', '#27869a']
panels = [
    ('rotation180_isotropic_snr1', 'timely', 'Timely reversal detection', 'Isotropic noise; first 6 steps'),
    ('variance_jump_isotropic_snr1', 'first32', 'Variance-only false events', 'Isotropic noise; first 32 steps'),
    ('variance_jump_rank1_snr1', 'first32', 'Variance-only false events', 'Rank-one noise; first 32 steps'),
]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), sharey=True)
y = np.arange(len(methods))
for ax, (case, metric, title, subtitle) in zip(axes, panels):
    row = next(r for r in report['records'] if r['metadata']['beta'] == .9
               and r['metadata']['case']['name'] == case)
    stats = [row['metrics']['isotropic_only'][m][metric] for m in methods]
    values = np.array([s['frequency'] for s in stats]) * 100
    lo = np.array([s['wilson95'][0] for s in stats]) * 100
    hi = np.array([s['wilson95'][1] for s in stats]) * 100
    errors = np.maximum(0, np.vstack([values - lo, hi - values]))
    ax.barh(y, values, color=colors, height=.56, alpha=.92)
    ax.errorbar(values, y, xerr=errors, fmt='none', ecolor='#222d35', capsize=3, linewidth=1)
    for pos, value, stat in zip(y, values, stats):
        ax.text(max(2, value + 2) if value < 80 else value - 3, pos,
                f"{stat['events']}/1024", va='center',
                ha='left' if value < 80 else 'right',
                color='#1d2930' if value < 80 else 'white', fontsize=9)
    ax.set_title(title + '\n' + subtitle, fontsize=11, loc='left', pad=12)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Streams (%)', fontsize=10)
    ax.grid(axis='x', alpha=.16)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    if metric == 'first32':
        ax.axvline(5, color='#9d2d2d', linestyle='--', linewidth=.8, alpha=.8)
axes[0].set_yticks(y, labels, fontsize=10)
axes[0].invert_yaxis()
fig.suptitle('One aggregate gradient: covariance geometry changes the answer',
             fontsize=15, x=.02, ha='left', fontweight='bold')
fig.text(.02, .875, 'Beta = 0.9, SNR = 1. Tuned gates use isotropic calibration; t and original use fixed thresholds.', fontsize=10)
fig.text(.02, .015, '512 calibration streams; 1,024 new evaluation streams per case. Error bars: marginal Wilson 95% intervals. Detection only.', fontsize=9)
fig.subplots_adjust(left=.18, right=.985, top=.75, bottom=.15, wspace=.15)
fig.savefig(ROOT / 'gate_comparison.png', dpi=180)
plt.close(fig)

if __name__ == '__main__':
    print(ROOT / 'gate_comparison.png')
