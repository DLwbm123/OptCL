"""One exact response control, and a trainer-only intervention for attribution."""
from matrix_window_v363.optimizer import Evidence
from matrix_validation_v365.controls import make as baseline


class FreshReset(Evidence):
    """Keep the current-window evidence stream and replace only the old targets."""

    def _refresh(self):
        for ps in self.groups.values():
            for p in ps:
                s=self.state[p]
                # The stored gap is T - W_entry Q. Keep CUDA graph buffer addresses.
                s["target"].sub_(s["gap"])
        super()._refresh()


def make(params,arm,plan):
    if arm=="fresh_reset":
        return FreshReset(params,mode="fresh",lr=.1,k=32,interval=20,every=10,
                          rms=.00035,prior=80.,vector_factor=.25,iterations=4,beta=.85,
                          strength=1.)
    return baseline(params,"window" if arm=="stop" else arm,plan)


def turn_off(opt):
    """Experimental intervention only. Keep both clock and momentum intact."""
    cfg=opt.param_groups[0]
    assert cfg["strength"]==1.
    cfg["strength"]=0.
    for ps,_ in opt.layout:
        opt.state[ps[0]]["reduction"].zero_()
