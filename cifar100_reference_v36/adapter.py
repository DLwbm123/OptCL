"""Use the upstream class and pretrained optimizer factories with a growing head."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def bytes_of(obj):
    def tensors(x):
        if isinstance(x, torch.Tensor):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from tensors(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from tensors(v)
        elif hasattr(x, "__dict__"):
            yield from tensors(vars(x))
    storage = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in tensors(obj)}
    return sum(storage.values())


class Reference:
    def __init__(self, model, group, arm, books, upstream, deterministic=False):
        self.deterministic = deterministic
        self.current = model.fc
        self.rows = nn.Module()
        for name, p in model.fc.named_parameters():
            self.rows.register_parameter(name, nn.Parameter(p[-10:]))
        body = nn.Module()
        for name, block in model.named_children():
            if name != "fc":
                key = "stem" if arm == "class" and name == "conv1" else name
                body.add_module(key, block)
        m = SimpleNamespace(backbone=body, head=self.rows)
        if arm == "class":
            path = Path(__file__).resolve().parent / "reference"
            src = load_module(path / "fogo.py", "interventions.upstream_class")
            cfg = load_module(path / "config.py", "upstream_cfg").CONFIG
            self.opt = src.get_fogo_optimizer(m, model_type=cfg["model"], lr=cfg["lr"],
                                              codebook_state_dict=books, task_id=group, **cfg["fogo"])
        else:
            cfg = SimpleNamespace(model="RESNET18_PACS", optimizer=arm, lr=5e-5,
                                  fogo=upstream.get_fogo_config())
            self.opt = upstream.get_optimizer(m, cfg, saved_codebooks=books, task_id=group)
        params = [p for pg in self.opt.param_groups for p in pg["params"]]
        expected = list(body.parameters()) + list(self.rows.parameters())
        assert len(params) == len(expected) and {id(p) for p in params} == {id(p) for p in expected}
        self.memory = arm != "muon"
        if self.memory:
            self.opt.set_task(group)
            self.opt.begin_task_snapshot()
        self.steps = 0

    def zero_grad(self):
        self.current.zero_grad(set_to_none=True)
        self.opt.zero_grad()

    def step(self):
        for view, p in zip(self.rows.parameters(), self.current.parameters()):
            view.grad = p.grad[-10:]
        if not self.deterministic:
            self.opt.step()
        else:
            enabled = torch.are_deterministic_algorithms_enabled()
            warn = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                self.opt.step()
            finally:
                torch.use_deterministic_algorithms(enabled, warn_only=warn)
        self.steps += 1

    def end(self, expected_steps=540):
        assert self.steps == expected_steps
        if self.memory:
            self.opt.freeze_current_codebooks()
            books = self.opt.codebook_state_dict()
            assert bytes_of(books) > 0
            return books
        return None
