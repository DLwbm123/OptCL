#!/usr/bin/env python3
"""One-backward, within-batch directional statistics for a dense MLP.

This is a resource-model feasibility demonstration, not an optimizer or a
validated alert gate. Standard backward computes the mean-batch gradient.
Hooks additionally contract each example's implicit gradient with an externally
owned, fixed direction. They never materialize a B-by-P gradient tensor.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn


class DenseMLP(nn.Module):
    def __init__(self, input_dim=64, width=128, output_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, width)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(width, output_dim)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


class DirectionalBatchProbe:
    """Collect per-example projections using output-gradient hooks.

    Assumptions: all trainable parameters belong to dense Linear layers; every
    layer sees a [B, features] tensor; loss is the arithmetic mean of B
    independent example losses; the external direction is fixed before this
    batch. Activations are referenced (detached), not copied.

    Additional arithmetic per Linear layer is grad_output @ direction_weight,
    with shape [B, input_features], followed by row-wise contraction. Persistent
    added numeric state is one B-vector; no direction vector is copied.
    """
    def __init__(self, model, direction):
        self.direction = direction
        self.projections = None
        self.batch_size = None
        self.layer_calls = 0
        self._handles = []
        parameter_names = set(dict(model.named_parameters()))
        if set(direction) != parameter_names:
            raise ValueError("direction must contain all and only model parameters")
        represented = set()
        for name, layer in model.named_modules():
            if not isinstance(layer, nn.Linear):
                continue
            prefix = name + "." if name else ""
            represented.add(prefix + "weight")
            if layer.bias is not None:
                represented.add(prefix + "bias")
            self._handles.append(layer.register_forward_hook(self._forward_hook(prefix)))
        if represented != parameter_names:
            self.close()
            raise ValueError("this demo supports trainable dense Linear parameters only")

    def begin(self, x):
        self.batch_size = int(x.shape[0])
        if (self.projections is None or self.projections.shape != (self.batch_size,)
                or self.projections.dtype != x.dtype or self.projections.device != x.device):
            self.projections = torch.zeros(self.batch_size, dtype=x.dtype, device=x.device)
        else:
            self.projections.zero_()
        self.layer_calls = 0

    def _forward_hook(self, prefix):
        def install(layer, inputs, output):
            x = inputs[0].detach()
            if x.ndim != 2 or x.shape[0] != self.batch_size:
                raise ValueError("expected one [B, features] activation per layer")
            weight_direction = self.direction[prefix + "weight"]
            bias_direction = self.direction.get(prefix + "bias")

            def contract(grad_output):
                # grad_output includes 1/B from the mean-batch loss. Multiply
                # the final projection by B to recover the individual loss.
                with torch.no_grad():
                    projected_input = grad_output.matmul(weight_direction)
                    contribution = torch.einsum("bi,bi->b", projected_input, x)
                    if bias_direction is not None:
                        contribution.add_(grad_output.matmul(bias_direction))
                    self.projections.add_(contribution, alpha=float(self.batch_size))
                    self.layer_calls += 1
                return grad_output

            output.register_hook(contract)
        return install

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def example_losses(prediction, target):
    return (prediction - target).square().mean(dim=1)


def make_direction(model, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {name: torch.randn(p.shape, generator=generator, dtype=p.dtype)
            / math.sqrt(p.numel()) for name, p in model.named_parameters()}


def one_backward(model, x, target, probe=None):
    model.zero_grad(set_to_none=True)
    if probe is not None:
        probe.begin(x)
    loss = example_losses(model(x), target).mean()
    loss.backward()  # The only autograd backward entry in the actual algorithm.
    return 1


def aggregate_projection(model, direction):
    return sum((p.grad * direction[name]).sum()
               for name, p in model.named_parameters())


def validation():
    torch.manual_seed(2026120601)
    batch_size, input_dim, width, output_dim = 8, 7, 11, 5
    model = DenseMLP(input_dim, width, output_dim).to(dtype=torch.float64)
    oracle = copy.deepcopy(model)
    direction = make_direction(model, seed=2026120602)
    x = torch.randn(batch_size, input_dim, dtype=torch.float64)
    target = torch.randn(batch_size, output_dim, dtype=torch.float64)
    probe = DirectionalBatchProbe(model, direction)
    try:
        main_backward_calls = one_backward(model, x, target, probe)
        projections = probe.projections.detach().clone()  # Validation output only.
        mean_gradient_projection = aggregate_projection(model, direction).item()
        expected_layer_calls = 2
        assert probe.layer_calls == expected_layer_calls
    finally:
        probe.close()

    # B separate calls are an independent CHECK, not part of the algorithm.
    # This model has no dropout or any stochastic/cross-example operations.
    # We contract each sample immediately and never stack B-by-P gradients.
    explicit = []
    parameters = list(oracle.named_parameters())
    for i in range(batch_size):
        loss_i = example_losses(oracle(x[i:i+1]), target[i:i+1]).sum()
        grads = torch.autograd.grad(loss_i, [p for _, p in parameters])
        explicit.append(sum((g * direction[name]).sum().item()
                            for (name, _), g in zip(parameters, grads)))
    explicit = torch.tensor(explicit, dtype=torch.float64)
    mean_error = abs(projections.mean().item() - mean_gradient_projection)
    sample_error = (projections - explicit).abs().max().item()
    assert mean_error < 1e-11, mean_error
    assert sample_error < 1e-11, sample_error
    return {
        "dtype": "float64", "batch_size": batch_size,
        "input_dim": input_dim, "hidden_width": width, "output_dim": output_dim,
        "main_algorithm_backward_calls": main_backward_calls,
        "main_hook_layer_calls": expected_layer_calls,
        "oracle_autograd_calls_for_validation_only": batch_size,
        "mean_projection": projections.mean().item(),
        "mean_gradient_dot_direction": mean_gradient_projection,
        "absolute_mean_identity_error": mean_error,
        "maximum_per_example_oracle_error": sample_error,
        "unbiased_estimated_variance_of_batch_mean_projection":
            projections.var(unbiased=True).item() / batch_size,
        "forms_batch_by_parameter_gradient_tensor": False,
        "checks_passed": True,
    }


def summarize_ms(values):
    data = torch.tensor(values, dtype=torch.float64) * 1000
    q = torch.quantile(data, torch.tensor([.25, .5, .75], dtype=torch.float64))
    return {"median_ms": q[1].item(), "q25_ms": q[0].item(),
            "q75_ms": q[2].item(), "iqr_ms": (q[2] - q[0]).item()}


def benchmark(repeats, warmups):
    torch.manual_seed(2026120603)
    batch_size, input_dim, width, output_dim = 32, 64, 128, 16
    baseline = DenseMLP(input_dim, width, output_dim).to(dtype=torch.float32)
    instrumented = copy.deepcopy(baseline)
    direction = make_direction(instrumented, seed=2026120604)
    x = torch.randn(batch_size, input_dim)
    target = torch.randn(batch_size, output_dim)
    probe = DirectionalBatchProbe(instrumented, direction)
    baseline_times, probe_times, paired_ratios = [], [], []
    try:
        for _ in range(warmups):
            one_backward(baseline, x, target)
            one_backward(instrumented, x, target, probe)
        for trial in range(repeats):
            current = {}
            # Alternate order to reduce consistent order/warm-cache bias.
            order = (False, True) if trial % 2 == 0 else (True, False)
            for use_probe in order:
                start = time.perf_counter_ns()
                if use_probe:
                    one_backward(instrumented, x, target, probe)
                else:
                    one_backward(baseline, x, target)
                current[use_probe] = (time.perf_counter_ns() - start) * 1e-9
            baseline_times.append(current[False])
            probe_times.append(current[True])
            paired_ratios.append(current[True] / current[False])
    finally:
        probe.close()
    base_stats, probe_stats = summarize_ms(baseline_times), summarize_ms(probe_times)
    parameter_count = sum(p.numel() for p in baseline.parameters())
    scalar_bytes = x.element_size()
    return {
        "device": "cpu", "torch_num_threads": torch.get_num_threads(),
        "dtype": "float32", "batch_size": batch_size,
        "input_dim": input_dim, "hidden_width": width, "output_dim": output_dim,
        "parameter_count": parameter_count, "warmup_pairs": warmups,
        "timed_pairs": repeats,
        "timed_scope": "zero_grad + forward + mean MSE loss + one backward; no optimizer update",
        "hook_registration_in_timed_scope": False,
        "baseline": base_stats, "with_directional_hooks": probe_stats,
        "ratio_of_median_times": probe_stats["median_ms"] / base_stats["median_ms"],
        "median_paired_ratio": torch.tensor(paired_ratios).median().item(),
        "baseline_seconds_per_trial": baseline_times,
        "directional_seconds_per_trial": probe_times,
        "memory_payload_estimates_not_measured_peak": {
            "external_existing_direction_bytes": parameter_count * scalar_bytes,
            "new_batch_scalar_accumulator_bytes": batch_size * scalar_bytes,
            "largest_explicit_hook_temporaries_bytes_approx":
                (batch_size * max(input_dim, width) + 2 * batch_size) * scalar_bytes,
            "referenced_activation_bytes_no_clone":
                batch_size * (input_dim + width) * scalar_bytes,
            "excluded": "allocator/autograd bookkeeping, backend workspaces, model parameters, gradients, existing activations; references can extend lifetimes",
        },
        "backward_calls_per_timed_iteration": 1,
        "interpretation": "illustrative small dense CPU workload only; not optimizer throughput or a model-independent cost claim",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups nonnegative")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = {"purpose": "one-backward directional variance feasibility, not a trained optimizer or calibrated detector",
              "torch_version": torch.__version__,
              "validation": validation(), "benchmark": benchmark(args.repeats, args.warmups)}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
