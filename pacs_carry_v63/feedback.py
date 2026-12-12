"""Feedback of actual residuals, discarded at every task boundary."""
import torch
from domain import factor,regress,capture


@torch.no_grad()
def correct(ctl,debt,rule):
    x,log,wanted = ctl.commit(debt,extra=True)
    measured,z = capture(ctl.model,ctl.data,ctl.pair)
    assert torch.equal(x,measured)
    e = wanted-z
    if rule=="project":
        sent = x@regress(x,factor(x,ctl.history),e)
    else:
        sent = e
    log.update(unserved=float(e.norm()),sent=float(sent.norm()),target=float(wanted.norm()),
               discarded=float((e-sent).norm()))
    assert torch.isfinite(sent).all()
    return x,log,sent
