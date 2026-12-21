"""Spectral updates with a one-sided penalty on coherent parameter drift.

Requires only a parameter iterable, dense total gradients and optional task
boundaries. No module introspection, data hooks, saved examples or class IDs.
"""
import math
import torch


def unit(x):
    return x / torch.linalg.vector_norm(x).clamp_min(1.e-20)


def soften(x, steps):
    """Smooth polar iteration on the shorter side, singular values in [0,1]."""
    t = x.size(0) > x.size(1)
    y = unit(x.T.contiguous() if t else x)
    for _ in range(steps):
        y = torch.addmm(y, y @ y.T, y, beta=1.5, alpha=-.5)
    return unit(y.T.contiguous() if t else y)


def merge(old, new, rank):
    """Truncate the PSD sum in factored form. Zero columns carry zero mass."""
    if old is not None:
        new = torch.cat((old.double(), new), dim=1)
    _, rot = torch.linalg.eigh(new.T @ new)
    return (new @ rot[:, -rank:]).float().contiguous()


def compress(d, rank, left=None, right=None):
    """Merge the leading modes of the realized displacement into two sketches."""
    k = min(rank, max(1, min(d.shape)//4))
    x = unit(d.double())
    reverse = x.size(0) > x.size(1)
    y = x.T if reverse else x
    values, vectors = torch.linalg.eigh(y @ y.T)
    u = vectors[:, -k:]
    s = values[-k:].clamp_min(0).sqrt()
    a, b = u*s, y.T @ u
    return (merge(left, b if reverse else a, k),
            merge(right, a if reverse else b, k))


def subspace(factor):
    length = torch.linalg.vector_norm(factor, dim=0)
    return torch.where(length > length.max()*1.e-5, factor / length.clamp_min(1.e-20), 0.)


def project(z, u, v):
    """Orthogonal projection onto the union of left and right matrix subspaces."""
    left = u @ (u.T @ z)
    return left + ((z-left) @ v) @ v.T


def limit_motion(p, z, energy, penalty, diffusion):
    """Solve a rank-one squared hinge proximal problem."""
    norm2 = (z*z).sum()
    outward = (z*p).sum().clamp_min(0.)
    denom = ((1+penalty)*norm2 + diffusion*energy).clamp_min(1.e-30)
    return p - z * (penalty*outward/denom)


class SpectralDrift(torch.optim.Optimizer):
    """One task or a sequence. Call finish_task() at each observed task switch.

    Groups use the same update law. The rms setting is the unpenalized matrix
    radius per entry at the group's base rate. The optimizer never needs the
    identity of the model, its layers, its tasks or its label space.
    """
    columns = ("count", "history", "proposed_sq", "motion_sq", "removed_sq",
               "work", "uphill", "coherence", "projected_sq", "outward")

    def __init__(self, params, lr=.1, *, rms=.00025, beta=.85, iterations=4,
                 rank=6, penalty=12., diffusion=12., vector_factor=.25):
        if not (lr > 0 and rms > 0 and 0 <= beta < 1 and iterations >= 0 and
                rank > 0 and penalty >= 0 and diffusion > 0 and vector_factor >= 0):
            raise ValueError("invalid optimizer configuration")
        if not all(math.isfinite(z) for z in (lr,rms,beta,penalty,diffusion,vector_factor)):
            raise ValueError("nonfinite hyperparameter")
        super().__init__(params, dict(lr=lr, base=lr, rms=rms, beta=beta, iterations=iterations,
                                     rank=rank, penalty=penalty, diffusion=diffusion,
                                     vector_factor=vector_factor))
        self.invalidate()

    def invalidate(self):
        self._graph = self._key = None
        self._warm = 0

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.invalidate()

    @torch.no_grad()
    def _prepare(self, p):
        if p.dtype not in (torch.float32, torch.float64):
            raise TypeError("use FP32 or FP64 master parameters")
        s = self.state[p]
        if "audit" in s:
            return
        s["audit"] = p.new_zeros(len(self.columns))
        if p.ndim < 2:
            return
        w = p.flatten(1)
        s["entry"] = w.clone()
        s["m"] = torch.zeros_like(w)
        s["energy"] = p.new_zeros(())
        if "left" in s:
            s["u"] = subspace(s["left"]).to(w)
            s["v"] = subspace(s["right"]).to(w)

    def _kernel(self, active):
        for p, cfg in active:
            s = self.state[p]
            if p.ndim < 2:
                f = cfg["vector_factor"] if s.get("previous", False) else 1.
                p.add_(p.grad, alpha=-.6823278038280193*cfg["lr"]*f)
                s["audit"][0].add_(1.)
                continue
            g = p.grad.flatten(1)
            w = p.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g, 1-beta)
            h = torch.lerp(g, s["m"], beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposed = soften(h, cfg["iterations"])*(-radius)
            track = "u" in s
            zeros = s["energy"].new_zeros(())
            if track:
                z = project(w-s["entry"], s["u"], s["v"])
                drift = (z*z).sum()
                coherence = drift / (drift + cfg["diffusion"]*s["energy"]).clamp_min(1.e-30)
                outward = ((z*proposed).sum() > 0).to(g)
                d = limit_motion(proposed, z, s["energy"], cfg["penalty"], cfg["diffusion"])
            else:
                d = proposed
                coherence = outward = zeros
            value = w + d
            actual = value - w
            if track:
                q = project(actual, s["u"], s["v"]).square().sum()
                s["energy"].add_(q)
            else:
                q = zeros
            work = -(actual*g).sum()
            one = torch.ones_like(work)
            line = torch.stack([one,one if track else zeros,proposed.square().sum(),
                                actual.square().sum(),(proposed-actual).square().sum(),work,
                                (work < 0).to(g),coherence,q,outward])
            s["audit"].add_(line)
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def step(self, closure=None, *, graph=False):
        if closure is not None:
            raise ValueError("use the total gradient already accumulated")
        active = []
        for cfg in self.param_groups:
            if not math.isfinite(cfg["lr"]) or cfg["lr"] < 0:
                raise ValueError("invalid group learning rate")
            for p in cfg["params"]:
                if p.grad is not None:
                    if p.grad.layout != torch.strided:
                        raise TypeError("dense gradients required")
                    self._prepare(p)
                    active.append((p,cfg))
        if not active:
            return
        if not graph:
            self._kernel(active)
            return
        if not all(p.is_cuda and p.device == active[0][0].device for p,_ in active):
            raise ValueError("graph mode requires a single CUDA device")
        key = tuple((p.data_ptr(),p.grad.data_ptr(),p.grad.stride(),cfg["lr"]) for p,cfg in active)
        if key != self._key:
            self.invalidate()
            self._key = key
        if self._warm < 5:
            self._kernel(active)
            self._warm += 1
            return
        if self._graph is None:
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._kernel(active)
        self._graph.replay()

    @torch.no_grad()
    def finish_task(self):
        """Keep only compressed parameter-motion factors and an age indicator."""
        self.invalidate()
        lines = []
        sizes, steps = 0, []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                state = self.state.get(p, {})
                if "audit" not in state:
                    continue
                line = state["audit"].double().cpu()
                if not torch.isfinite(line).all() or not torch.isfinite(p).all():
                    raise ArithmeticError("nonfinite update")
                steps.append(int(line[0]))
                keep = {"previous":True}
                if p.ndim >= 2:
                    lines.append(line)
                    left, right = compress(p.flatten(1)-state["entry"], cfg["rank"],
                                           state.get("left"), state.get("right"))
                    keep.update(left=left, right=right)
                    sizes += left.nbytes+right.nbytes
                self.state[p] = keep
        if not steps:
            raise ValueError("no updates")
        totals = torch.stack(lines).sum(0) if lines else torch.zeros(len(self.columns))
        stats = dict(zip(self.columns, totals.tolist(), strict=True))
        return dict(blocks=len(lines), steps=max(steps), min_steps=min(steps),
                    history_bytes=sizes, totals=stats)
