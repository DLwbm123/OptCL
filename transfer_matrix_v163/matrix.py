"""Fixed-cost matrix map. Matrices are short side first, with optional batch axes."""
import math
import torch


def tr(x):
    return x.transpose(-1, -2)


def dot(x, y):
    return (x * y).sum((-2, -1), keepdim=True)


def sq(x):
    return dot(x, x)


def norm(x):
    return sq(x).sqrt()


def root(x):
    p = torch.asinh((x.clamp_min(0)*3).sqrt()*1.5)/3
    return 3/(3+4*torch.sinh(p).square())


def flat(x):
    a = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
    return a if a.shape[0] <= a.shape[1] else a.T


class Polynomial:
    def __init__(self, device, dtype, gamma=1.):
        self.gamma = gamma
        k = torch.arange(8, dtype=dtype, device=device)
        theta = (k+.5)*math.pi/8
        self.nodes = ((1-torch.cos(theta))/2).unsqueeze(0)
        self.map = torch.cos(theta[:, None]*k[None, :])/4
        self.map[:, 0] /= 2
        self.ids = {}

    def __call__(self, g, lr):
        m = g.size(-2)
        scale = self.gamma*m/sq(g).clamp_min(1e-24)
        if not self.gamma:
            return -lr*g, scale, scale
        if m not in self.ids:
            self.ids[m] = torch.eye(m, device=g.device, dtype=g.dtype)
        eye = self.ids[m]
        s = (g @ tr(g))*scale
        s2 = s@s
        bound = torch.minimum(s.abs().sum(-1).amax(-1)[...,None,None],
                              norm(s2).sqrt()).clamp_min(1e-12)*(1+2e-6)
        coeff = root(bound*self.nodes) @ self.map
        c = coeff.split(1, dim=-1)
        z = s/bound
        j = eye - 2*z
        j2 = eye - 8*z + 8*(s2/bound.square())
        j3 = 2*(j2@j)-j
        j4 = 2*(j2@j2)-eye
        p = c[0]*eye+(c[1]-c[7])*j+(c[2]-c[6])*j2+(c[3]-c[5])*j3+c[4]*j4
        p = p + 2*(j4@(c[5]*j+c[6]*j2+c[7]*j3))
        p = .5*(p+tr(p))
        return (-lr)*(p@g), scale/(lr*lr), bound


def state(u, y, t):
    h = tr(u)@y
    val, v = torch.linalg.eigh((h+tr(h))*.5)
    pos = val > 0
    h = (v*val.clamp_min(0).unsqueeze(-2))@tr(v)
    keep = (v*pos.unsqueeze(-2))@tr(v)
    y = u@h+(y-u@(tr(u)@y))@keep
    yn = torch.linalg.matrix_norm(y, ord=2, keepdim=True)
    return u, y, t, h, yn


def adjust(b, h, g, memory, arm, nu, eps_curv):
    """Return a planned update and diagnostics. No state mutation here."""
    u, y, t, H, yn = memory
    E = tr(u)@b
    K = t + tr(y)@b
    bn = norm(b)
    c = nu/(yn+norm(t)/bn.clamp_min(1e-25)+eps_curv)
    if arm == "project":
        C = tr(u)@g
        D = K-C*(dot(C,K)/sq(C).clamp_min(1e-30))
    else:
        omega = K@tr(E)
        D = (.5*(omega-tr(omega)))@E
    dn = norm(D)
    D = D/dn.clamp_min(1e-27)
    gain = dot(K,D).clamp_min(0)
    v = dot(D,H@D).clamp_min(0)
    r = D@tr(D)
    bd = b@tr(D)
    rhs = c*gain
    a = 1+c*v+h*sq(bd)
    d = h*sq(r)
    cap = rhs/(1+c*v)
    if arm == "project":
        j = E@tr(D)
        rhs = (rhs+dot(E,D)+h*dot(b@tr(E),bd)).clamp_min(0)
        a = a+h*(dot(E@tr(E),r)+dot(j,tr(j))).clamp_min(0)
        a = a+(-3*h*dot(j,r)).clamp_min(0)*cap
    radius = torch.minimum(cap,(rhs/a)*root(d*(rhs/a).square()/a))
    radius = torch.where((bn>0)&(dn>1e-27),radius,0.)
    sign = 1 if arm=="reverse" else -1
    z = (sign*radius)*D
    dx = u@z
    x = b+dx
    # Relative error is normalized by the reference progress in each block.
    progress = dot(g,dx).abs()/dot(g,b).abs().clamp_min(1e-19)
    risk = dot(K,z)+.5*dot(z,H@z)
    diag = torch.cat([radius/bn.clamp_min(1e-25),progress,risk,
                      norm(x),bn,dot(g,b),gain],dim=-1)
    return x,diag


def exact(g, rate, gamma=1.):
    # Audit only. Never invoked by an optimizer step.
    l, sig, r = torch.linalg.svd(g,full_matrices=False)
    s = sig.square()*(gamma*g.shape[-2]/sig.square().sum(-1,keepdim=True).clamp_min(1e-28))
    return (l*(-rate*sig*root(s)).unsqueeze(-2))@r
