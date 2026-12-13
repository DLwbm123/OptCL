# Response allocation for incremental learning

[step.py](step.py) and [blocks.py](blocks.py) apply a correction after a proposed sequence of training steps. The proposal optimizer keeps its moments. The correction stores a task-entry anchor and receives only a consistent panel of **current training examples**. The caller controls the interval and the expanded classifier. The classifier must be a linear layer called `fc`, with the newly added rows last. Batch normalization uses fixed running statistics. Neither the incoming panel nor the anchor is carried over a task boundary.

For a scalar correction use the following pattern inside a task. Capture the initial features once, after expansion. Call the ordinary optimizer for one interval before each commit. The function `capture()` must return features and logits on the same ordered, unaugmented training data each time, in evaluation mode with gradients disabled.

```python
from response_optimizer import ResponseStep

step = ResponseStep(model, capture()[0], width=10)
for epoch in range(15):
    train_one_epoch(model, optimizer)
    x, z = capture()
    with strict_fp32():
        exit_features, diagnostics = step.commit(x, z, lambda: capture()[0])
```

The ResNet-18 block variant also evaluates two partial networks made from entry and proposed blocks. See [engine.py](engine.py) for the call sequence and [qp.py](qp.py) for the three-variable constrained solve. This solver is shared with the [v40 development study](../cifar100_secant_v40/derivation_zh.md). There is no claim that these ordered hybrid contrasts are invariant to the order of substituting the blocks.

[readout.py](readout.py) implements the **separate** task-end analytic classifier. It accumulates normalized training-feature moments. Its predictions never enter optimization. The code reports both the actual growing head and this shared readout for each trained method. There is no inference-time task index.

Run `python -m response_optimizer.check` from the repository root to check transfer, interpolation, old-row invariance, readout state restoration and agreement with a batch ridge solution. The ten-task [data and evaluation code](cifar.py) uses the original project layout and a cached ResNet-18 ImageNet initialization. See the experiment protocols for preprocessing and access to evaluation data.

## Paired experiments

The [trajectory factory](portfolio.py) builds an update rule at each task boundary. [Recomputation](stream.py) reuses the task entrance model to produce ordered hybrid features in batches. [The temporal variant](temporal.py) retains a committed model for training the next task and a temporary residual for the deployed weights. One deployed network predicts every seen class. A new task resumes the committed parameters and the associated training statistics, independent of all evaluation values. This needs an additional parameter copy during deployment.

[Coordinate transport](frame.py) estimates an orthogonal map on the current training panel only. It updates the historical Gram matrix and feature-label cross moment before adding the new observations. The exact finite transport acts on the readout. The optional infinitesimal rotation correction acts on the objective for choosing a parameter update. They have separate controls.

The upstream optimizer adapter in [v36](../cifar100_reference_v36/adapter.py) uses a view of the ten trainable rows. See [v60](../cifar100_repeat_v60/report_zh.md) for the local deterministic update used in subsequent paired runs. No third-party optimizer sources or model files are redistributed here.

## Reversible deployment

The [tiled implementation](tiled.py) reuses the disposable proposal when writing the temporary backbone. Its [end-to-end example](../cifar100_workspace_v118/run.py) shows how to keep the accepted classifier rows, validate the inverse and restore the backbone before the next task. Use disjoint ordered lists of contiguous FP32 tensors on one device. `selected_into(live, base, target)` overwrites both `live` and `target`. Retain `base` until `verify(live, code, base)` succeeds. On failure restore from the intact base and discard the incomplete encoding. During evaluation keep the live parameters unchanged. Call `restore_into(live, code)` exactly once, then restore the saved classifier rows. The temporary endpoint approximates the proposal. The inverse restores the accepted parameters bit for bit under the tested arithmetic. See the [paired workspace measurements](../cifar100_workspace_v118/report_zh.md). The official comparison retains the original full backup.
