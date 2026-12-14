"""Estimate a low-response row mode once per task. Independent of labels and layer names."""
import torch
from matrix import tr, norm, sq, dot, flat


def detect(left, right, memory, cfg):
    m = left.shape[-1]
    c = (left+right)*.5
    values, vec = torch.linalg.eigh(c)
    q = vec[..., :1]
    if memory is not None:
        u, y = (v.double() for v in memory[:2])
        sy = y/norm(y).clamp_min(1e-25)
        basis = torch.linalg.qr(torch.cat([u,sy], -1), mode="reduced")[0]
        q = q - basis@(tr(basis)@q)
    qn = norm(q)
    q = q / qn.clamp_min(1e-25)
    energy = torch.maximum(tr(q)@left@q,tr(q)@right@q)*m
    second = values[..., 1:2, None]*m
    ok = (energy <= cfg["weak"]) & (second >= cfg["strong"]) & (qn >= 1e-4)
    return (q*ok).float(), ok, energy, second


def displace(q, g, w, x, rate):
    a = tr(q)@g
    v = tr(q)@(w+x)
    r = v-a*(dot(v,a)/sq(a).clamp_min(1e-30))
    return -rate*(q@r)


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.count = 0
        self.sums, self.selected = {}, {}
        self.blocks = []
        self.peak = torch.zeros(3, device="cuda")

    @torch.no_grad()
    def observe(self, key, g, memory=None):
        if self.count >= self.cfg["window"]:
            return
        half = self.cfg["window"]//2
        gram = (g@tr(g)).double()
        unit = gram/gram.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None].clamp_min(1e-30)
        if key not in self.sums:
            self.sums[key] = [torch.zeros_like(unit),torch.zeros_like(unit)]
        self.sums[key][self.count//half].add_(unit/half)
        if self.count == 2*half-1:
            left, right = self.sums.pop(key)
            q, mask, e, s = detect(left, right, memory, self.cfg)
            n = mask.numel()
            use = int(mask.sum())
            if use:
                self.selected[key] = q
            self.blocks.append(dict(index=key, shape=list(g.shape), count=n, active=use,
                                    energy=e.flatten().tolist(), second=s.flatten().tolist(),
                                    chosen=mask.flatten().tolist()))

    @torch.no_grad()
    def adjust(self, key, g, w, x, memory=None):
        if key not in self.selected or self.count < self.cfg["window"]:
            return x
        dx = displace(self.selected[key], g, w, x, self.cfg["decay"])
        error = dot(g,dx).abs()/dot(g,x).abs().clamp_min(1e-19)
        old = norm(tr(memory[1])@dx).max() if memory is not None else dx.new_zeros(())
        step = norm(dx)/norm(x).clamp_min(1e-25)
        self.peak.copy_(torch.maximum(self.peak,torch.stack([error.max(), old, step.max()])))
        return x+dx

    def stats(self):
        assert not self.sums and sum(v["count"] for v in self.blocks) == 21
        e, a, r = self.peak.tolist()
        assert e < 1e-4 and a < 1e-7
        return dict(blocks=self.blocks, max_progress_error=e, max_old_action=a,
                    max_step_ratio=r, active=sum(z["active"] for z in self.blocks),
                    extra_bytes=sum(v.numel()*v.element_size() for v in self.selected.values()))


class FirstPass:
    """Observe native T1 block calls in exactly their original order."""
    def __init__(self, net, parts, original, cfg):
        self.groups = list(parts)+[None]
        self.net = net
        self.original = original
        self.key = 0
        self.detector = Detector(cfg)

    def __call__(self, g, lr):
        k = self.key
        b, h, bound = self.original(g,lr)
        d = self.detector
        if k in d.selected:
            ps = self.groups[k]
            w = torch.stack([flat(p) for p in ps]) if g.ndim == 3 else flat(self.net.fc.weight)
            assert g.shape == w.shape
            b = d.adjust(k, g, w, b)
        d.observe(k, g)
        self.key = (self.key+1) % len(self.groups)
        if not self.key:
            d.count += 1
        return b, h, bound
