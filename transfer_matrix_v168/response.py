"""First-order descent with per-exit response balls. All leading axes are batch axes."""
import torch


def inner(x,y):
    return (x*y).sum((-2,-1),keepdim=True)


def sq(x):
    return inner(x,x)


def turn(x):
    return x.transpose(-1,-2)


def blocks(x,rank):
    # ... m (kr) -> ... k m r
    return x.unflatten(-1,(-1,rank)).transpose(-3,-2)


def join(x):
    return x.transpose(-3,-2).flatten(-2)


def excess(ref,step,base_norm):
    u = ref+step
    n = sq(u).sqrt()
    # Rationalized radius excess. Avoid subtracting nearly equal norms when
    # a new step is small relative to the currently accumulated displacement.
    inc = (2*inner(ref,step)+sq(step)).clamp_min(0)
    scale = (inc/(n*(n+base_norm)).clamp_min(1e-30)).clamp_max(1.)
    return u*scale


def contract(g,x,v,d,rank,floor):
    """v and d can both be scaled by 1/sqrt(k). Costs three skinny products.

    Returns the projected proposal, its error certificates and activity counters.
    No dependence on layer identity, data type of the task, or task labels.
    """
    ref = blocks(d,rank)
    change = blocks(x@v,rank)
    radii = sq(ref).sqrt()
    residual = excess(ref,change,radii)
    e = join(residual)
    c = e@turn(v)
    cv = c@v
    q,r,h = sq(e),sq(c),sq(cv)
    tiny = 1e-30
    # Distance to any feasible update, and a quadratic majorant on the convex penalty.
    distance = q/r.clamp_min(tiny)
    majorant = r/h.clamp_min(tiny)
    alpha = torch.minimum(distance,majorant)
    work = -inner(g,x)
    cost = -inner(g,c)
    allowance = (1.-floor)*work.clamp_min(0)/cost.clamp_min(tiny)
    s = torch.where(cost>0,torch.minimum(alpha,allowance),alpha)
    s = torch.where((r>tiny)&(work>0),s,0.)
    result = x-s*c
    # Evaluate the realized excess under this proposal, not just the signed cross term.
    after = join(excess(ref,change-blocks(s*cv,rank),radii))
    q1 = sq(after)
    xx = sq(x)
    frac = (sq(residual)>0).float().mean(-3)
    finite_work = work>1e-18
    progress = torch.where(finite_work,-inner(g,result)/work.clamp_min(1e-18),1.)
    upper = torch.relu(q1-q+s*r)/(xx+1e-20)
    dist_error = torch.relu(sq(result)-xx+s*q)/(xx+1e-20)
    info = torch.cat([frac,(q>0).float(),(s<alpha).float(),xx,sq(result),q,q1,sq(s*c),
                      torch.relu(floor-progress),upper,dist_error],dim=-1)
    return result,info
