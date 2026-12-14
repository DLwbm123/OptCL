"""Small FP64 identities plus an FP32 reference / replay equivalence test."""
import torch
import copy
from engine import base, cfg, study, MatrixStep, setup
from rule import Rule, spread
from matrix import dot, norm, tr, exact, state, flat


@torch.no_grad()
def check_spectrum():
    rows = []
    for size, width in ((1, 7), (4, 11), (16, 16), (9, 256)):
        g = torch.randn(5, size, width, dtype=torch.float64, device="cuda")
        g[0].zero_()
        g[1] = g[1, :1].clone().expand(size, width)
        b = exact(g, base.RATE)
        u, d, v = torch.linalg.svd(b, full_matrices=False)
        for rho in (cfg["rho"], -cfg["rho"]):
            s, on = spread(g, b, rho)
            lam = d.square()/d.square().norm(dim=-1,keepdim=True).clamp_min(1e-28)
            raw = (u*(d*(1-rho*lam)).unsqueeze(-2))@v
            ratio = dot(g,b)/dot(g,raw).clamp_max(-1e-24)
            a = norm(raw*ratio-s).max().item()
            sym = s@tr(g)
            e = norm(sym-tr(sym)).max().item()
            p = (dot(g,s)-dot(g,b)).abs().max().item()
            assert max(a, e, p) < 1e-10 and on.sum() == 4 and (s[0] == 0).all()
            rows.append(dict(rows=size, width=width, rho=rho, absolute=a, symmetry=e, slope=p))
    return rows


@torch.no_grad()
def replay():
    net = base.initialize(373)
    base.expand(net, 0, 373)
    base.expand(net, 10, 373)
    history = []
    for group in base.group_weights(net):
        m, n = flat(group[0]).shape
        u = torch.linalg.qr(torch.randn(len(group),m,8,device="cuda"))[0]
        history.append(state(u, u.clone(), torch.zeros(len(group),8,n,device="cuda")))
    base.poly = study.high
    dev = [copy.deepcopy(net) for _ in range(3)]
    ref = study.Profile(net, 1, "turn", 373, history, graph=True)
    items = [ref] + [MatrixStep(f, 373, history, Rule(a, cfg), graph=j!=1)
                     for j,(f,a) in enumerate(zip(dev, ("joint","spread","spread")))]
    for _ in range(9):
        for opt in items:
            opt.zero_grad()
        for ps in zip(*(o.net.parameters() for o in items)):
            r = torch.randn_like(ps[0])*.00025
            for p in ps:
                if p.grad is None:
                    p.grad = r.clone()
                else:
                    p.grad.copy_(r)
        for opt in items:
            opt.step()
    result = {}
    for tag, (a,b) in zip(("reference","graph"), ((items[0],items[1]),(items[2],items[3]))):
        weight = max((p-q).abs().max().item() for p,q in zip(a.net.parameters(),b.net.parameters()))
        drift = max((x[2]-y[2]).abs().max().item() for x,y in zip(a.history,b.history))
        assert weight == drift == 0, (tag, weight, drift)
        result[tag] = dict(weight=weight, drift=drift)
    return result


if __name__ == "__main__":
    setup()
    torch.manual_seed(3471)
    base.write("check.json", dict(spectrum=check_spectrum(), replay=replay()))
    print("ok")
