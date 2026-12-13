"""One response. All five actions fixed from training data before scoring."""
from pathlib import Path
import runpy
import sys
import math
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"transfer_state_v141"), str(ROOT/"transfer_transport_v144")]
source = runpy.run_path(str(ROOT/"transfer_state_v141/train.py"))
from state import flat, write, state
from engine import now
from transport import response, Planes
from planes import Axes, redistribute, compare
from scoring import panel


class Capture:
    """Let the shared trainer construct exactly the same teacher gradient as v144."""
    def apply(self, before, proxy, index):
        self.teacher = flat(proxy)


def dot(a, b):
    return float((a.double()*b.double()).sum())


def norm(x):
    return float(x.double().norm())


def fork(t, j, x, y, risk_ids):
    cfg = t.cfg
    p = t.matrices
    group = t.opt.param_groups[0]
    assert len(t.opt.param_groups) == 1 and group["weight_decay"] == 0
    beta, beta2 = group["betas"]
    def slots(key):
        return flat([t.opt.state[z][key] for z in p])
    start = now()
    passive = -beta*slots("exp_avg")*response(beta2*slots("exp_avg_sq"), group, j, cfg["horizon"])[1]
    capture = Capture()
    t.engine = capture
    t.advance(j, x, y, turn=True)
    reference = state(t.ps, t.opt, j)
    raw = flat(p)
    gradient = flat([z.grad for z in p])
    first = slots("exp_avg")
    s, total = response(slots("exp_avg_sq"), group, j, cfg["horizon"])
    ratio = s/total
    assert torch.all(ratio > 0) and torch.all(ratio <= 1)
    proposal = -total*first-passive
    right = j % 2 == 0
    score, guard = capture.teacher, gradient*ratio
    prior, active, count = Planes(p, cfg["angle"]).change(proposal, guard, score, right)
    base_seconds = now() - start
    axes = Axes(p, proposal, right)
    pilot = axes.coordinates(prior, cfg["angle"])
    assert int((pilot != 0).sum()) == int(active)
    reconstructed = axes.change(pilot)
    recovery = norm(reconstructed-prior)/max(norm(prior), 1.e-40)
    assert recovery < 1.e-5
    a = axes.tangent(score)
    b = axes.tangent(guard)
    before = panel(t, risk_ids)
    stamp = now()
    try:
        write(p, raw+ratio*prior)
        risk_grad = panel(t, risk_ids, before)
    finally:
        write(p, raw)
    risk_seconds = now()-stamp
    assert torch.equal(flat(p), raw)
    derivative = axes.tangent(risk_grad*ratio, pilot)
    assert torch.isfinite(derivative).all()
    rng = np.random.default_rng(cfg["seed_offset"] + t.seed*1000 + j)
    directed, random, stats = redistribute(axes, pilot, a, b, derivative, cfg, rng)
    checks = {name: compare(pilot, coord, a, b) for name, coord in
              (("directed", directed), ("random", random))}
    for row in checks.values():
        assert max(row[k] for k in ("old_error", "new_error", "distance_error")) < 1.e-6
    equal = abs(norm(directed-pilot) - norm(random-pilot))/max(norm(pilot), 1.e-40)
    assert equal < 1.e-6
    half = axes.coordinates(prior, cfg["angle"]/2)
    draws = torch.as_tensor(rng.choice([-1., 1.], len(pilot)), device=pilot.device)
    # Apply candidate changes in training precision, retaining the original second moment.
    def candidate(d, chord):
        d = d.float()
        w = raw+ratio*d
        m = first-d/total
        dw, dm = w-raw, m-first
        actual = dw-(total-s)*dm
        linear = dot(gradient, dw)
        teacher = dot(score, d)
        tolerance = max(norm(chord), 1.e-40)
        assert torch.isfinite(w).all() and torch.isfinite(m).all()
        info = dict(accepted=linear <= 0 and teacher <= 0, linear=linear, teacher=teacher,
                    response=norm(d), weight=norm(dw), moment=norm(dm),
                    release_error=norm(actual-d)/tolerance,
                    chord_error=abs(norm(d)-norm(chord))/tolerance,
                    norm_error=abs(norm(proposal.double()+d)-norm(proposal))/max(norm(proposal), 1.e-40))
        assert max(info["norm_error"], info["chord_error"]) < 1.e-5
        wt, mt = reference[0].clone(), reference[1].clone()
        wt[t.mask] = w
        mt[t.mask] = m
        return (wt, mt, reference[2]), info

    states, details = {}, {}
    for name, coord in (("pilot", pilot), ("directed", directed), ("random", random), ("half", half)):
        d = prior if name=="pilot" else axes.change(coord)
        states[name], details[name] = candidate(d, coord)
    if not details["pilot"]["accepted"]:
        states["pilot"] = reference
    if not details["half"]["accepted"]:
        states["half"] = reference
    fallback = not all(details[k]["accepted"] for k in ("pilot", "random", "directed"))
    if fallback or stats["moved_blocks"] == 0:
        states["directed"] = states["random"] = states["pilot"]
    changed = any(not torch.equal(u, v) for u, v in zip(states["directed"][:2], states["pilot"][:2]))
    if changed:
        assert not fallback and stats["moved_blocks"] > 0
    elapsed = now() - start
    # These diagnostic endpoints are never passed to the optimizer or used to pick a candidate.
    extras = {}
    for name, coord in (("reverse", -pilot), ("plus", draws*pilot.abs()), ("minus", -draws*pilot.abs())):
        w = reference[0].clone()
        w[t.mask] = raw+ratio*axes.change(coord).float()
        extras[name] = w
    assert torch.equal(flat(t.ps), reference[0]) and torch.equal(slots("exp_avg"), first)
    return reference, states, extras, dict(
        step=j, right=right, pilot_recovery=recovery, checks=checks, stats=stats,
        effective=changed, fallback=fallback, arms=details, risk_grad=norm(risk_grad),
        active=int(active), count=count, match_error=equal, pilot_seconds=base_seconds,
        risk_seconds=risk_seconds, total_seconds=elapsed)
