"""Construct both outer views solely from the 50,000 training images."""
import pickle
import numpy as np
from PIL import Image
import torch


def split(path, plan):
    with path.open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    y = np.asarray(data["fine_labels"])
    x = data["data"]
    assert x.shape == (50000, 3072) and (np.bincount(y) == 500).all()
    rng = np.random.RandomState(plan["partition"])
    hold = np.zeros(len(y), dtype=bool)
    for j in range(100):
        take = rng.permutation(np.flatnonzero(y == j))
        start = plan.get("offset", 0)
        hold[take[start:start+plan["heldout"]]] = True
    assert (np.bincount(y[hold]) == plan["heldout"]).all()

    class View(torch.utils.data.Dataset):
        def __init__(self, root, train, download, transform):
            assert len(transform.transforms) == 2
            assert type(transform.transforms[0]).__name__ == "ToTensor"
            assert type(transform.transforms[1]).__name__ == "Normalize"
            self.ids = np.flatnonzero(~hold if train else hold)
            self.targets = y[self.ids].tolist()
            self.classes = list(range(100))
            buf = torch.from_numpy(x[self.ids]).reshape(-1, 3, 32, 32).float().div_(255.)
            self.saved = transform.transforms[1](buf)
            image = Image.fromarray(x[self.ids[0]].reshape(3,32,32).transpose(1,2,0))
            assert torch.equal(self.saved[0], transform(image))

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            return self.saved[i], self.targets[i]
    return View


def describe(ds, job):
    assert ds.n_chunks == 10 and job[0] in (2, 3)
    train = [len(z) for z in ds._train_datasets]
    tests = [len(z) for z in ds._task_test_datasets]
    names = [sorted(map(int, r)) for r in ds._task_schedule]
    assert train == [4275 if job[0] == 2 else 4500]*10 and tests == [500]*10
    assert sorted(sum(names, [])) == list(range(100)) and all(len(z) == 10 for z in names)
    groups = [ds._train_datasets, ds._task_test_datasets]
    if job[0] == 2:
        assert [len(t) for t in ds._valid_datasets] == [225]*10
        groups.append(ds._valid_datasets)
    all_ids = []
    for views in groups:
        for labels, v in zip(names, views, strict=True):
            ids = np.asarray(v.indices)
            all_ids.extend(v.dataset.ids[ids].tolist())
            assert sorted(set(np.asarray(v.dataset.targets)[ids])) == labels
    assert sorted(all_ids) == list(range(50000))
    return dict(train=train, tests=tests, sequence=names)


def setup(loop, plan, original):
    init = loop.init
    def prepare(job, logger):
        cfg, module, runner = init(job, logger)
        module.datasets.CIFAR100 = split(original/"data"/"cifar-100-python"/"train", plan)
        return cfg, module, runner
    loop.init = prepare
    loop.describe = describe
