"""Run with python -m response_optimizer.check."""
import torch
from torch import nn
from torch.nn import functional as F
from . import JointReadout, ResponseStep
from .step import contrast


@torch.no_grad()
def check():
    torch.manual_seed(32024)
    model = nn.Module()
    model.body, model.fc = nn.Linear(5, 8), nn.Linear(8, 6)
    panel = torch.randn(57, 5)
    entry = model.body(panel)
    start = model.body.weight.clone()
    old = model.fc.weight[:3].clone()
    ctl = ResponseStep(model, entry, 3)
    model.body.weight.add_(torch.randn_like(start)*.1)
    candidate = model.body(panel)
    z = model.fc(candidate)
    d = contrast((candidate-entry)@model.fc.weight[-3:].T).double()
    # Independent explicit least-squares problem with d auxiliary rows.
    h = torch.cat((entry.double(), torch.ones(len(entry), 1)), 1)
    penalty = (entry.double()-entry.double().mean(0)).square().sum()/8
    regularizer = torch.eye(9, dtype=torch.double)[:-1]*penalty.sqrt()
    design = torch.cat((h, regularizer))
    rhs = torch.cat((d, torch.zeros(8, 3)))
    r = (design @ torch.linalg.lstsq(design, rhs).solution-rhs).square().sum()
    moved, report = ctl.commit(candidate, z, lambda: model.body(panel), 3)
    assert abs(report["a"]-float(r/(r+3*(d.square().sum()-r)))) < 1e-10
    assert torch.equal(model.fc.weight[:3], old)
    torch.testing.assert_close(moved, entry+report["a"]*(candidate-entry))
    joint = JointReadout(8, 6, "cpu")
    y = torch.arange(6).repeat_interleave(19)
    joint.observe(entry, y[:57], 3)
    restore = JointReadout(8, 6, "cpu")
    restore.load_state_dict(joint.state_dict())
    torch.testing.assert_close(joint(entry), restore(entry))
    joint.observe(moved, y[57:], 6)
    restore.load_state_dict(joint.state_dict())
    x = F.normalize(torch.cat((entry, moved)).double())
    h = x-x.mean(0)
    g = h.T @ h
    b = torch.linalg.solve(g+torch.eye(8, dtype=g.dtype)*g.trace()/8,
                           h.T @ F.one_hot(y).double())
    torch.testing.assert_close(restore(moved), h[57:] @ b+1/6, atol=1.e-11, rtol=1.e-11)
    print("Independent augmented solve, old rows, affine path, state restore, and joint fit pass.")


if __name__ == "__main__":
    check()
