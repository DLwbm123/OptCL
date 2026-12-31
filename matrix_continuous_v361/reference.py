"""Run the same boundary-aware PACS reference as the fixed-head v169 comparison."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


class Reference:
    def __init__(self, net, kind, seq=None):
        # The study enters the v169 source directory before constructing the data stream.
        from backend import ImageStep, cfg, inventory
        from transfer_matrix_v169.train import reference_factory
        from cifar100_reference_v36 import adapter

        if seq is None:
            plan = json.loads(Path(__file__).with_name("plan.json").read_text())
            _, _, order, _ = plan["jobs"][int(os.environ["ROW"])]
            seq = SimpleNamespace(names=cfg["fixed"]["orders"][order])
        assert kind in cfg["models"] and len(seq.names) == 4
        # v208 imports a different module as 'adapter'. Only the historical
        # reference loader needs that unqualified name to resolve to v36.
        previous = sys.modules.get("adapter")
        sys.modules["adapter"] = adapter
        try:
            self.build = reference_factory(seq, True)
        finally:
            if previous is None:
                del sys.modules["adapter"]
            else:
                sys.modules["adapter"] = previous
        self.net, self.kind = net, kind
        self.image_step, self.inventory = ImageStep, inventory
        self.bytes_of = adapter.bytes_of
        self.expect_rates = cfg["rates"]
        self.t = -1
        self.active = self.books = self.frozen = None

    def begin(self, t):
        assert self.active is None and t == self.t + 1
        self.t = t
        self.active = self.image_step(self.net, self.kind, "fogo", t, self.books, self.build)
        inner = self.active.inner
        assert inner.deterministic
        self.rates = [float(g["lr"]) for g in inner.opt.param_groups]
        assert self.rates == self.expect_rates, self.rates
        self.loaded = self.inventory(inner.opt.codebook_state_dict()) if t else None
        assert self.loaded == self.frozen
        self.steps = 0

    def zero_grad(self):
        self.active.zero_grad()

    def step(self):
        self.active.step()
        self.steps += 1

    def finish(self):
        assert self.steps > 0
        self.books = self.active.end(self.steps)
        self.frozen = self.inventory(self.books)
        for name, status in self.frozen.items():
            assert status["tasks"] == list(range(self.t + 1))
            assert status["centers"] > (self.loaded[name]["centers"] if self.t else 0)
        self.active = None
        return dict(steps=self.steps, history_bytes=self.bytes_of(self.books),
                    centers=self.frozen, loaded=self.loaded, rates=self.rates)
