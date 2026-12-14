"""Exact log-probability chain rule. Keep the original full teacher backward."""
import torch


def parts(z,old,q):
    seen=z.index_select(1,old)
    full=-(q*z.log_softmax(-1).index_select(1,old)).sum(1)
    conditional=-(q*seen.log_softmax(-1)).sum(1)
    mass=(z.logsumexp(1)-seen.logsumexp(1))*q.sum(1)
    return full,conditional,mass


def combine(v,selection):
    a,b,c=selection
    if a==b:
        g=v[a]["teacher"]
    elif a=="-":
        g=v[b]["mass"]
    elif b=="-":
        g=v[a]["conditional"]
    else:
        g=v[a]["conditional"]+v[b]["mass"]
    return dict(teacher=g,within=v[c]["within"],outside=v[c]["outside"])
