"""Frozen capacity x observation diagnostics; no autonomous CL claims.

Run from any directory: python observability_v09/run.py --out /tmp/optcl-v09
Existing output CSVs are never overwritten. All eigensketches receive observed
vectors only; the true axes are used exclusively by data generation/evaluation
and the explicitly named oracle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

D, B, WARM, NEW, RETURN = 64, 32, 192, 96, 32
ETA, BETA, BETA2 = .04, .9, .999
CONDITIONS = ("iid", "balanced", "exact_fit")
SOURCES = ("batch_gradient", "sample_gradient", "features")
REPRESENTATIONS = tuple(f"{s}_r{r}" for s in SOURCES for r in (1, 2)) + ("v08_shadow", "oracle", "empty")
FIXED = (2, 16, 32, 96)


class PSDStream:
    """Incremental top-r eigensketch, with observed residual rank expansion.

    Keeps r eigenvectors/eigenvalues. Y is a current batch of observed vectors,
    never a historic sample cache. A full batch may temporarily span more than r
    dimensions before truncation. This probe's observations span <=2 dimensions.
    """
    def __init__(self, rank):
        self.rank = rank
        self.q = np.empty((D, 0))
        self.values = np.empty(0)

    def update(self, y):
        y = np.asarray(y).reshape(-1, D)
        scale = np.max(np.linalg.norm(y, axis=1))
        if scale <= 1e-24:
            return
        augmented = self.q.copy()
        residual = y - (y @ augmented) @ augmented.T
        while True:
            norms = np.linalg.norm(residual, axis=1)
            j = int(np.argmax(norms))
            if norms[j] <= 1e-10 * scale:
                break
            axis = residual[j] / norms[j]
            augmented = np.column_stack((augmented, axis))
            residual -= (residual @ axis)[:, None] * axis
            if augmented.shape[1] >= D:
                break
        coeff = y @ augmented
        small = coeff.T @ coeff / len(y)
        old_rank = len(self.values)
        small[:old_rank, :old_rank] += np.diag(self.values)
        values, vectors = np.linalg.eigh(small)
        inds = np.argsort(values)[::-1][:self.rank]
        inds = inds[values[inds] > max(1e-24, values[-1] * 1e-12)]
        self.values = values[inds]
        self.q = augmented @ vectors[:, inds]


def old_loss(theta, u, w):
    return .5 * ((theta @ u - 1.) ** 2 + (theta @ w) ** 2)


def old_draw(rng, condition):
    if condition == "balanced":
        z1, z2, noise = rng.normal(size=(3, B // 2))
        return np.repeat(z1, 2), np.column_stack((z2, -z2)).reshape(-1), np.repeat(noise, 2)
    return rng.normal(size=(3, B))


def warm(seed, condition):
    rng = np.random.default_rng(seed)
    axes = np.linalg.qr(rng.normal(size=(D, 3)))[0]
    u, w, v = axes.T
    coefficients = np.array([1., 0.]) if condition == "exact_fit" else np.zeros(2)
    momentum_coefficients = np.zeros(2)
    second = np.zeros(D)
    estimators = {f"{source}_r{rank}": PSDStream(rank) for source in SOURCES for rank in (1, 2)}
    v08 = np.zeros(D)
    gradient_w_energy = 0.
    sample_w_energy = 0.
    for n in range(WARM):
        z1, z2, noise = old_draw(rng, condition)
        residual = (coefficients[0] - 1.) * z1 + coefficients[1] * z2
        if condition != "exact_fit":
            residual -= .05 * noise
        feature = z1[:, None] * u + z2[:, None] * w
        sample_g = residual[:, None] * feature
        gc = np.array([np.mean(residual * z1), np.mean(residual * z2)])
        # Paired arithmetic in balanced condition is exact in the coordinates
        # used to generate this linear model; no optimizer reads these axes.
        if condition == "balanced" and coefficients[1] == 0.:
            assert abs(gc[1]) < 1e-12
            gc[1] = 0.
        g = gc[0] * u + gc[1] * w
        gradient_w_energy += gc[1] ** 2
        sample_w_energy += np.mean((residual * z2) ** 2)
        observations = {"batch_gradient": g[None, :], "sample_gradient": sample_g, "features": feature}
        for source, data in observations.items():
            for rank in (1, 2):
                estimators[f"{source}_r{rank}"].update(data)
        norm = np.linalg.norm(g)
        if norm > 1e-24:
            h = g / norm
            if np.linalg.norm(v08) < .5:
                v08 = h
            else:
                alignment = v08 @ h
                if alignment ** 2 >= .90:
                    proposed = v08 + .05 * alignment * (h - alignment * v08)
                    v08 = proposed / np.linalg.norm(proposed)
        momentum_coefficients = BETA * momentum_coefficients + (1 - BETA) * gc
        second = BETA2 * second + (1 - BETA2) * g * g
        coefficients -= ETA * momentum_coefficients / (1 - BETA ** (n + 1))
    theta = axes[:, :2] @ coefficients
    momentum = axes[:, :2] @ momentum_coefficients
    qmap = {name: estimator.q for name, estimator in estimators.items()}
    qmap["v08_shadow"] = v08[:, None] if np.linalg.norm(v08) > .5 else np.empty((D, 0))
    qmap["oracle"] = axes[:, :2]
    qmap["empty"] = np.empty((D, 0))
    identification = []
    for name, q in qmap.items():
        values = estimators[name].values if name in estimators else []
        identification.append(dict(seed=seed, condition=condition, representation=name,
            rank=q.shape[1], coverage_u=float(np.sum((q.T @ u) ** 2)),
            coverage_w=float(np.sum((q.T @ w) ** 2)), coverage_v=float(np.sum((q.T @ v) ** 2)),
            eig1=float(values[0]) if len(values) else 0., eig2=float(values[1]) if len(values)>1 else 0.,
            switch_old=float(old_loss(theta, u, w)), gradient_w_energy=gradient_w_energy,
            sample_w_energy=sample_w_energy))
    return axes, theta, momentum, second, qmap, identification


def controlled(seed, condition, axes, checkpoint, momentum, second, qmap, interference):
    u, w, v = axes.T
    axis = (u if interference == "on" else w) + v
    target = 2. if interference == "on" else 1.
    names = [(controller, representation) for controller in ("momentum", "adam_metric") for representation in REPRESENTATIONS]
    count = len(names)
    theta = np.broadcast_to(checkpoint, (count, D)).copy()
    m = np.broadcast_to(momentum, (count, D)).copy()
    second = np.broadcast_to(second, (count, D)).copy()
    q = np.zeros((count, D, 2))
    for i, (_, representation) in enumerate(names):
        learned = qmap[representation]
        q[i, :, :learned.shape[1]] = learned
    active = np.sum(q * q, axis=1) > .5
    adam = np.array([controller == "adam_metric" for controller, _ in names])
    segment_old, discrete_old = np.full(count, np.nan), np.full(count, np.nan)
    segment_step, fractional_step, discrete_step = np.full(count, NEW + 1), np.full(count, NEW + 1.), np.full(count, NEW + 1)
    revisit = np.full(count, RETURN + 1)
    switch_old = old_loss(theta, u, w)
    snapshots = {}
    # Independent stream is deterministic and paired across cases/conditions.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 987654]))
    for n in range(NEW + RETURN):
        z1, z2, noise = rng.normal(size=(3, B))
        new = n < NEW
        if new:
            residual = theta @ axis - target
            error = residual[:, None] * z1 - .05 * noise
            g = np.mean(error * z1, axis=1)[:, None] * axis
        else:
            error = (theta @ u - 1)[:, None] * z1 + (theta @ w)[:, None] * z2 - .05 * noise
            g = np.mean(error * z1, axis=1)[:, None] * u + np.mean(error * z2, axis=1)[:, None] * w
        m = BETA * m + (1 - BETA) * g
        second = BETA2 * second + (1 - BETA2) * g * g
        step = -ETA * m / (1 - BETA ** (WARM + n + 1))
        metric = np.ones_like(step)
        metric[adam] = 1 / (np.sqrt(second[adam] / (1 - BETA2 ** (WARM + n + 1))) + 1e-8)
        step *= metric
        if new:
            metric_q = metric[:, :, None] * q
            gram = np.einsum("npi,npj->nij", q, metric_q)
            gram[:, 0, 0] += ~active[:, 0]
            gram[:, 1, 1] += ~active[:, 1]
            rhs = np.einsum("npi,np->ni", q, step)
            factors = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
            step -= np.einsum("npi,ni->np", metric_q, factors)
            assert np.max(np.abs(np.einsum("npi,np->ni", q, step))) < 2e-10
            after = residual + step @ axis
            bound = np.sign(residual) * np.sqrt(.2)
            crossed = np.isnan(segment_old) & ((residual - bound) * (after - bound) <= 0) & (after != residual)
            weight = (bound[crossed] - residual[crossed]) / (after[crossed] - residual[crossed])
            segment_old[crossed] = old_loss(theta[crossed] + weight[:, None] * step[crossed], u, w)
            segment_step[crossed] = n + 1
            fractional_step[crossed] = n + weight
        theta += step
        ol = old_loss(theta, u, w)
        if new:
            nl = .5 * (theta @ axis - target) ** 2
            hit = np.isnan(discrete_old) & (nl <= .1)
            discrete_old[hit] = ol[hit]
            discrete_step[hit] = n + 1
            if n + 1 in FIXED:
                snapshots[n + 1] = (ol.copy(), nl.copy())
        if n >= NEW - 1:
            revisit[(revisit == RETURN + 1) & (ol <= .005)] = n - (NEW - 1)
    rows = []
    for i, (controller, representation) in enumerate(names):
        row = dict(seed=seed, condition=condition, interference=interference,
            controller=controller, representation=representation, switch_old=switch_old[i],
            segment_old=segment_old[i], segment_step=segment_step[i], fractional_step=fractional_step[i],
            discrete_old=discrete_old[i], discrete_step=discrete_step[i], revisit=revisit[i])
        for budget, (old, new) in snapshots.items():
            row[f"old_{budget}"] = old[i]
            row[f"new_{budget}"] = new[i]
        rows.append(row)
    return rows


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 256:
        raise ValueError("The frozen evaluation has at most 256 seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    for file in ("identification.csv", "control.csv", "v08_reproduction.csv", "metadata.json"):
        if (args.out / file).exists():
            raise FileExistsError(args.out / file)
    started = time.perf_counter()
    identifications, controls = [], []
    for condition in CONDITIONS:
        for seed in range(79000, 79000 + args.seeds):
            axes, theta, momentum, second, qmap, rows = warm(seed, condition)
            identifications.extend(rows)
            for interference in ("on", "off"):
                controls.extend(controlled(seed, condition, axes, theta, momentum, second, qmap, interference))
        print(condition, args.seeds, "seeds finished", flush=True)
    write_rows(args.out / "identification.csv", identifications)
    write_rows(args.out / "control.csv", controls)
    original = Path(__file__).resolve().parents[1] / "direction_v08" / "run.py"
    spec = importlib.util.spec_from_file_location("original_v08", original)
    v08 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v08)
    reproduced = []
    keys = "seed scenario track arm switch_old matched_old reach revisit alignment interventions".split()
    for scenario in ("rank2_on", "rank2_off"):
        for fork in (True, False):
            for seed in range(79000, 79000 + args.seeds):
                reproduced.extend(dict(zip(keys, row)) for row in v08.simulate(seed, scenario, fork))
    write_rows(args.out / "v08_reproduction.csv", reproduced)
    duration = time.perf_counter() - started
    metadata = dict(base_commit="56848308014a813034c0f70f0b44744f94fd6707",
        seed_start=79000, seed_count=args.seeds, python=platform.python_version(), numpy=np.__version__,
        platform=platform.platform(), dtype="float64", wall_seconds=duration,
        blas_threads={key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        persistent_float_state_bytes=dict(momentum=8*D, adam=16*D,
            projected_momentum_rank2=8*(3*D+2), projected_adam_rank2=8*(4*D+2)),
        state_notes="Diagnostic FP64 counts include basis eigenvalues for learned rank 2; exclude model/gradient and temporary current-batch arrays. The controller freezes bases. FP32 analogues are half these counts. Metadata is not a measured peak-memory claim.",
        neural_network_runtime_measured=False, autonomous_memory_evaluated=False,
        files={file.name: sha(file) for file in (args.out / "identification.csv", args.out / "control.csv", args.out / "v08_reproduction.csv", Path(__file__), Path(__file__).with_name("protocol.md"))},
        original_v08_sha256=sha(original))
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("wall_seconds", round(duration, 2), flush=True)


if __name__ == "__main__":
    main()
