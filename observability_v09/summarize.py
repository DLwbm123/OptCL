"""Summarize the locked diagnostic; all raw per-seed values remain in CSVs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def paired(data, keys, value, first, second):
    a = data[data.representation == first].set_index(keys)[value]
    b = data[data.representation == second].set_index(keys)[value]
    delta = (a - b).dropna().to_numpy()
    n = len(delta)
    if n < 2:
        return f"n={n}"
    mean = delta.mean()
    radius = t.ppf(.975, n - 1) * delta.std(ddof=1) / np.sqrt(n)
    return f"{mean:+.6f} [{mean-radius:+.6f}, {mean+radius:+.6f}] ({n})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    def read_csv(name):
        plain = args.results / name
        return pd.read_csv(plain if plain.exists() else args.results / (name + ".gz"))
    identification = read_csv("identification.csv")
    control = read_csv("control.csv")
    reproduction = read_csv("v08_reproduction.csv")
    metadata = json.loads((args.results / "metadata.json").read_text())
    nseeds = metadata["seed_count"]
    assert len(identification) == nseeds * 3 * 9
    assert len(control) == nseeds * 3 * 2 * 2 * 9
    assert len(reproduction) == nseeds * 2 * 2 * 5
    lines = ["# v0.9: separating capacity, observations, and the update controller", "",
        f"Frozen evaluation: {nseeds} paired seeds, starting at {metadata['seed_start']}. Base: `{metadata['base_commit']}`. CPU diagnostic wall time: {metadata['wall_seconds']:.2f} s. See [protocol](../protocol.md) for the pre-evaluation design and [metadata](metadata.json) for versions and hashes.", "",
        "**Scope:** shadow estimators see one common momentum training trajectory. Learned representations are frozen at a known boundary; recovery also uses that boundary. These are identification/controller diagnostics, not evidence of an autonomous continual optimizer. `exact_fit` starts at the old optimum with zero noise, separately from the from-zero iid/balanced conditions. Adam with a rank-two parameter-space basis is deliberately over budget (four parameter-sized vectors).", "",
        "## 1. What the old observations identify", "",
        "Coverage is squared projection onto the learned span; 1 means fully represented and 0 means invisible. Retained eigenvalues are unnormalized sums of batch-average observed second moments. For rank-one sketches, repeated truncation need not equal a full offline covariance eigendecomposition. Empty ranks are never filled with random vectors.", "",
        "| Condition | Representation | Mean realized rank | Coverage u | Coverage w | Coverage free v | Eigenvalue 1 | Eigenvalue 2 | Switch old loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (condition, representation), g in identification.groupby(["condition", "representation"], sort=False):
        means = g.mean(numeric_only=True)
        lines.append(f"| {condition} | {representation} | {means['rank']:.2f} | {means.coverage_u:.6f} | {means.coverage_w:.6f} | {means.coverage_v:.3e} | {means.eig1:.6g} | {means.eig2:.6g} | {means.switch_old:.8f} |")
    lines.extend(["", "The iid experiment exposes the second direction in finite-batch gradients. Balanced batches remove that component from the aggregate gradient but preserve it in individual gradients. At exact fit, both loss-gradient sources vanish while the squared-loss feature Hessian remains informative. This experiment establishes these statements only for the specified linear models.", "",
        "## 2. Interference on the second old direction", "",
        "`Segment old` is evaluated at the first interpolated parameter-segment crossing of new loss 0.10. `Segment steps` counts completed updates containing that crossing; `Fractional steps` additionally interpolates its position. These interpolated points are not executed optimizer states. `Discrete old/steps` refer to the first actual iterate with new loss <=0.10. Coverage columns count attained seeds; reach misses are capped at 97. Revisit uses plain base-controller updates on the old task, with misses capped at 33.", "",
        "| Condition | Controller | Representation | Segment old | Segment steps | Fractional steps | Segment coverage | Discrete old | Discrete steps | Discrete coverage | Revisit |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    selected = ["batch_gradient_r2", "sample_gradient_r2", "features_r2", "v08_shadow", "oracle", "empty"]
    off = control[(control.interference == "off") & control.representation.isin(selected)]
    for (condition, controller, representation), g in off.groupby(["condition", "controller", "representation"], sort=False):
        m = g.mean(numeric_only=True)
        lines.append(f"| {condition} | {controller} | {representation} | {m.segment_old:.8f} | {m.segment_step:.2f} | {m.fractional_step:.2f} | {g.segment_old.notna().sum()}/{nseeds} | {m.discrete_old:.8f} | {m.discrete_step:.2f} | {g.discrete_old.notna().sum()}/{nseeds} | {m.revisit:.2f} |")
    lines.extend(["", "## 3. Capacity contrasts at a fixed observation source", "",
        "Marginal paired 95% t intervals; negative old-loss differences favor rank two. These comparisons use identical checkpoints, controllers, innovations, and observation sources. The sketch's admission/truncation rule is shared across capacities. They do not compare v0.8's selective admission rule to an otherwise identical rank-two gate.", "",
        "| Condition | Controller | Interference | Observation | Rank2 minus rank1: segment old | Rank2 minus rank1: discrete reach |",
        "|---|---|---|---|---|---|"])
    for (condition, controller, interference), g in control.groupby(["condition", "controller", "interference"], sort=False):
        for source in ("batch_gradient", "sample_gradient", "features"):
            first, second = source+"_r2", source+"_r1"
            lines.append(f"| {condition} | {controller} | {interference} | {source} | {paired(g, ['seed'], 'segment_old', first, second)} | {paired(g, ['seed'], 'discrete_step', first, second)} |")
    lines.extend(["", "## 4. Richer observations at the same rank-two capacity", "",
        "These intervals compare the same representation capacity and execution controller. Each paired comparison retains all jointly observed target crossings.", "",
        "| Condition | Controller | Interference | Contrast | Segment old difference |",
        "|---|---|---|---|---|"])
    for (condition, controller, interference), g in control.groupby(["condition", "controller", "interference"], sort=False):
        for first, second in (("sample_gradient_r2", "batch_gradient_r2"), ("features_r2", "sample_gradient_r2")):
            lines.append(f"| {condition} | {controller} | {interference} | {first} minus {second} | {paired(g, ['seed'], 'segment_old', first, second)} |")
    lines.extend(["", "## 5. Fixed-update budget outcomes on the second direction", "",
        "All entries are actual iterates. A single shared learning rate does not equate optimizers' effective step sizes. These results are a controller ablation, not a tuned compute–retention frontier.", "",
        "| Condition | Controller | Representation | Old @2 | New @2 | Old @16 | New @16 | Old @32 | New @32 | Old @96 | New @96 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for (condition, controller, representation), g in off.groupby(["condition", "controller", "representation"], sort=False):
        m = g.mean(numeric_only=True)
        cells = [condition, controller, representation] + [f"{m[f'{loss}_{budget}']:.6f}" for budget in (2,16,32,96) for loss in ("old", "new")]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## 6. Unmodified v0.8 on independent seeds", "",
        "This table runs the original `direction_v08/run.py` without changing its Oja rule, gate, controller, or initialization. It is separate from `v08_shadow`, whose basis is frozen after common momentum training in the diagnostic above. Original v0.8 interpolation convention is preserved.", "",
        "| Scenario | Track | Arm | Switch old | Matched old | Coverage | Reach | Revisit | Alignment |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"])
    for (scenario, track, arm), g in reproduction.groupby(["scenario", "track", "arm"], sort=False):
        m = g.mean(numeric_only=True)
        alignment = f"{m.alignment:.6f}" if np.isfinite(m.alignment) else "—"
        lines.append(f"| {scenario} | {track} | {arm} | {m.switch_old:.8f} | {m.matched_old:.8f} | {g.matched_old.notna().sum()}/{nseeds} | {m.reach:.2f} | {m.revisit:.2f} | {alignment} |")
    lines.extend(["", "## 7. Cost and limitations", "",
        "For the 64-parameter float64 diagnostic, nominal persistent float-state bytes are: momentum 512; Adam 1024; momentum plus two learned basis vectors and eigenvalues 1552; Adam plus that basis 2064. FP32 analogues halve these counts. The vectorized experiment also holds concurrent arms, input batches, and temporary eigenspaces, so these are algorithm-state accounting, not process peak-memory measurements. No neural-network or GPU overhead was measured.", "",
        "The feature statistic is an exact Hessian here because the model is linear and the loss is squared error. Using layer activations in a nonlinear network introduces an approximation and may protect irrelevant directions. Frozen full-rank protection would eventually remove all plasticity as more independent task directions accumulate. Autonomous admission, replacement, task recurrence, nonlinear drift, and a near-Adam state implementation remain untested.", "",
        "Raw data (losslessly compressed): [identification.csv.gz](identification.csv.gz), [control.csv.gz](control.csv.gz), [v08_reproduction.csv.gz](v08_reproduction.csv.gz). [Compressed manifest](compressed_manifest.json) records both compressed and original CSV SHA-256 hashes; original hashes also remain in metadata.json. The full controller CSV contains both interference directions and all capacities; no seed is removed for poor performance. The summarizer reads a local uncompressed CSV when present, otherwise the corresponding .csv.gz.", ""])
    (args.results / "summary.md").write_text("\n".join(lines))
    print(args.results / "summary.md")


if __name__ == "__main__":
    main()
