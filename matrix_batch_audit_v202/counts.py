"""Check batching and argmax implementations on identical, read-only tensors."""
import torch


@torch.no_grad()
def compare(study):
    model=study.model
    device=next(model.parameters()).device
    configs=[(m,m.training) for m in model.modules()]
    model.eval()
    try:
        items=[t for ds in study.task._task_test_datasets[:10] for t in ds]
        x=torch.stack([z[0] for z in items])
        y=torch.tensor([int(z[1]) for z in items])
        assert len(x)==5000
        def evaluate(groups):
            values=[model(batch.to(device)) for group in groups for batch in group.split(256)]
            cpu=torch.cat([z.cpu() for z in values],0)
            gpu=torch.cat([z.argmax(1).cpu() for z in values])
            return cpu,gpu
        split,grouped=evaluate(x.split(500))
        joint,merged=evaluate([x])
        hit=lambda v:[int(q.sum()) for q in (v==y).split(500)]
        gap=(split-joint).abs()
        delta=grouped!=merged
        pair=split.topk(2,1).values
        margin=pair[:,0]-pair[:,1]
        return dict(group_gpu=hit(grouped),group_cpu=hit(split.argmax(1)),
                    merged_gpu=hit(merged),merged_cpu=hit(joint.argmax(1)),
                    max_abs=float(gap.max()),changed=int(delta.sum()),
                    cpu_gpu_group=int((grouped!=split.argmax(1)).sum()),
                    cpu_gpu_merged=int((merged!=joint.argmax(1)).sum()),
                    largest_gap_changed=float(margin[delta].max()) if delta.any() else 0.,
                    changed_delta_max=float(gap[delta].max()) if delta.any() else 0.)
    finally:
        for m,b in configs:
            m.training=b
