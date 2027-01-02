"""Observe the existing evaluation forwards after the final training update."""
import torch


class FinalBatches:
    def __init__(self, runner):
        self.separate = {}
        self.before = self.after = None
        self.runner = runner
        self.task = runner.task
        self.task.test_task = self.wrap(self.task.test_task, True)
        self.task.test = self.wrap(self.task.test, False)

    def wrap(self, fn, individual):
        def watched(model, device, *args, **kw):
            if self.runner.calls != 1580:
                return fn(model, device, *args, **kw)
            logits = []

            def capture(net, inputs, scores):
                assert not net.training and scores.ndim == 2 and scores.size(1) == 10
                logits.append(scores.detach())

            monitor = model.register_forward_hook(capture)
            try:
                value = fn(model, device, *args, **kw)
            finally:
                monitor.remove()
            cells = torch.cat(logits)
            assert len(logits) == (8 if individual else 40)
            assert cells.shape == (2000 if individual else 10000, 10)
            if individual:
                self.separate[self.task.level] = (cells, value)
            elif kw.get("full", args[0] if args else False):
                self.after = cells, value
            else:
                self.before = cells, value
            return value
        return watched

    @torch.no_grad()
    def counts(self):
        full, value = self.after
        pre, first = self.before
        base = self.task._test_dataset
        assert len(base) == 10000
        groups = self.task._task_test_datasets
        seen = self.task._test_datasets[4]
        assert seen.dataset is base and list(seen.indices) == list(range(10000))
        assert len(groups) == len(self.separate) == 5
        assert sorted(int(i) for sub in groups for i in sub.indices) == list(range(10000))
        labels = torch.as_tensor(base.targets,device=full.device)
        separate = torch.empty_like(full)
        tails = torch.zeros(len(labels),device=full.device,dtype=torch.bool)
        hits = []
        for k, group in enumerate(groups):
            assert group.dataset is base and len(group.indices)==2000
            ids = torch.as_tensor(group.indices,device=full.device)
            z, raw = self.separate[k]
            separate.index_copy_(0, ids, z)
            tails[ids[7*256:]] = True
            hits.append(int((z.argmax(1)==labels[ids]).sum()))
            assert hits[-1] == round(2000*raw)
        tails[39*256:] = True
        assert torch.isfinite(separate).all() and torch.isfinite(full).all() and torch.isfinite(pre).all()
        a, b = separate.argmax(1), full.argmax(1)
        assert torch.equal(pre.argmax(1), b)
        assert int((b==labels).sum()) == round(10000*value) == round(10000*first)
        change = a != b
        distance = (separate-full).abs().amax(1)
        ordered = separate.topk(2,dim=1).values
        gap = ordered[:,0]-ordered[:,1]
        assert torch.all(gap[change] <= 2*distance[change]+1.e-6)
        return dict(split_hits=hits, full_hits=int((b==labels).sum()),
                    pooled_before=round(10000*first), changed=int(change.sum()),
                    split_lost=int(((a==labels)&change).sum()),
                    pooled_gained=int(((b==labels)&change).sum()),
                    changed_in_tail=int((tails & change).sum()),
                    max_logit_delta=float(distance.max()),
                    max_switched_margin=float(gap[change].max()) if change.any() else 0.,
                    pooled_repeat_delta=float((pre-full).abs().max()))
