"""Bridge for the existing shared-head v220/v221 training loops.

The trainer owns the task, losses, data, evaluation, and any replay. Only
parameters, total gradients, the schedule and internal state reach the kernel.
"""
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    from .optimizer import MatrixOptimizer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from matrix_trajectory_v228 import MatrixOptimizer


class _Schedule:
    """Translate the outer loop's step(rate) and task boundaries."""
    def __init__(self, params, stage, steps, rate, rule, seed, previous, stream):
        self.optimizer = MatrixOptimizer(params, steps_per_task=steps, lr=rate, rule=rule, seed=seed)
        self.calls = 0
        self.stream, self.lengths, self.write = stream, None, False
        if previous is not None:
            self.optimizer.load_state_dict(previous)
        opt = self.optimizer
        if (opt.stage != stage or opt.calls or opt.steps_per_task != steps or opt.seed != seed):
            raise ValueError("the previous task does not match this boundary")
        if stage and rule == "Match":
            if stream is None:
                raise ValueError("Match requires the paired Full trace")
            lengths = np.load(stream, allow_pickle=False)
            if (lengths.shape != (steps, opt.blocks) or lengths.dtype != np.float64
                    or not np.isfinite(lengths).all() or (lengths < 0).any()):
                raise ValueError("invalid length trace")
            self.lengths = torch.from_numpy(lengths).to(opt.device)
        if stage and rule == "Full" and stream is not None:
            self.write = True
            self.lengths = torch.empty(steps, opt.blocks, device=opt.device, dtype=torch.double)

    def step(self, rate):
        self.optimizer.param_groups[0]["lr"] = rate
        target = None if self.write or self.lengths is None else self.lengths[self.calls]
        self.optimizer.step(lengths=target)
        if self.write:
            self.lengths[self.calls].copy_(self.optimizer.last["length"])
        self.calls += 1

    def finish(self):
        data = self.optimizer.finish_task()
        if self.write:
            self.stream.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stream.with_suffix(".part")
            with tmp.open("wb") as file:
                np.save(file, self.lengths.cpu().numpy(), allow_pickle=False)
            tmp.replace(self.stream)
        return data


def operator(base, *, directory=None):
    """Factory accepted by class_ten_radius_v224.driver.run."""
    class Matrix(base):
        def __init__(self, model, task, state, stage, book):
            super().__init__(model, task, state, stage, book)
            if self.private:
                raise ValueError("this adapter expects the joint prediction protocol")
            ref = state.plan["reference"]
            if ref not in (220, 221):
                raise ValueError("expected the ten- or hundred-class development loop")
            stream = None
            if directory is not None and stage and state.rule in ("Full", "Match"):
                stream = Path(directory)/f"length-{ref}-{state.job[3]}-{stage}.npy"
                if state.rule == "Full" and stream.exists():
                    raise FileExistsError(stream)
            # Domain-specific independent probe stream. No class order or
            # training RNG state is used. stage and block are added in step().
            seed = 164927 + (ref-220)*1_000_000_007
            previous = getattr(state, "trajectory", None)
            if (previous is None) != (stage == 0):
                raise ValueError("missing or stale history at task boundary")
            self.op = _Schedule(model.parameters(), stage, state.batches*state.plan["epochs"],
                                state.plan["rate"], state.rule, seed, previous, stream)

        def finish(self):
            data = super().finish()
            self.state.trajectory = self.op.optimizer.state_dict()
            data.update(optimizer_history=data["checks"]["history_bytes"],
                        continuity_only=False,
                        external_scalar_control=self.op.lengths is not None and not self.op.write)
            return data

    return Matrix


def run(folder):
    """For a separately frozen plan. No dataset access on import."""
    from class_ten_radius_v224.driver import run as run_paired

    folder = Path(folder).resolve()
    run_paired(folder, lambda base: operator(base, directory=folder/"results"))


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
