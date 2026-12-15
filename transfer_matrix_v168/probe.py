"""Evaluation-only probes. No object in this module is passed to an optimizer."""
from collections import defaultdict
from copy import deepcopy
import torch
from torch.nn import functional as F
from history import flat, base, cfg


def region(name, kind):
    if kind == "cnn":
        return int(name[5]) if name.startswith("layer") else 0
    if "encoder_layer_" in name:
        return 1+int(name.split("encoder_layer_")[1].split(".")[0])//4
    if "encoder.ln." in name:
        return 3
    return 0


def roster(net):
    return {k:p for k,p in net.named_parameters() if not k.startswith("fc.")}


def views(net, kind):
    if kind=="cnn":
        return [net.maxpool,net.layer1,net.layer2,net.layer3,net.layer4,net.avgpool]
    b = net.trunk
    return [b.conv_proj]+list(b.encoder.layers)+[b.encoder.ln]


@torch.no_grad()
def embed(net,seq,kind):
    xs = defaultdict(list)
    def keep(i):
        def take(module,args,z):
            if z.ndim==4:
                z = z.mean((-1,-2))
            elif z.ndim==3:
                z = z[:,0]
            xs[i].append(z.float().clone())
        return take
    hooks = [b.register_forward_hook(keep(i)) for i,b in enumerate(views(net,kind))]
    try:
        for x,_ in seq.evalset.batches(seq.valid[0]):
            net(x)
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(xs[i]) for i in range(len(xs))]


def similarity(a,b):
    c = F.cosine_similarity(a,b).mean()
    a = a-a.mean(0)
    b = b-b.mean(0)
    ga,gb = a@a.T,b@b.T
    return [c.item(),((ga*gb).sum()/(ga.norm()*gb.norm()).clamp_min(1e-23)).item()]


@torch.no_grad()
def two_scores(net,seq,stage):
    out = []
    for i in (0,stage):
        seen = local = 0
        for x,y in seq.evalset.batches(seq.valid[i]):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z = net(x).float()
            lab = seq.lut[y]
            seen += (z.argmax(1)==lab).sum()
            local += (z[:,i*10:i*10+10].argmax(1)==lab-10*i).sum()
        out.extend([int(seen),int(local)])
    return out


class Probe:
    """The only full exit copy is an evaluator fixture and is never serialized."""
    @torch.no_grad()
    def __init__(self,net,seq,bank,kind,seed,sides=False):
        self.kind = kind
        clone = deepcopy(net).eval()
        self.features = embed(clone,seq,kind)
        self.origin = {n:p.detach().clone() for n,p in roster(net).items()}
        names = {p:n for n,p in net.named_parameters()}
        self.v = {}
        self.rand = {}
        gen = torch.Generator(device="cuda").manual_seed(seed+1729)
        for group,vs in zip(base.group_weights(net),bank.right[:-1]):
            for p,v in zip(group,vs):
                self.v[names[p]] = v.clone()
                self.rand[names[p]] = torch.linalg.qr(torch.randn(v.shape,device=v.device,generator=gen))[0]
        assert len(self.v)==sum(p.ndim in (2,4) for p in self.origin.values())
        self.side={}
        if sides:
            from two_sides import unpack
            for group,record in zip(base.group_weights(net),bank.left):
                l,_,mask=unpack(record[1],record[2])
                for p,q,used in zip(group,l,mask[0]):
                    r=torch.linalg.qr(torch.randn(q.shape,device=q.device,generator=gen)).Q*used[None,:]
                    self.side[names[p]]=(q,r)

    def gradient(self,net,seq):
        paras = dict(net.named_parameters())
        modes = [paras[k] for k in self.v]
        energy = torch.zeros(len(modes),5 if self.side else 3,device="cuda",dtype=torch.float64)
        assert len(seq.valid[0])==500
        for ids in seq.valid[0].split(50):
            x,y = next(seq.evalset.batches(ids))
            loss = F.cross_entropy(net(x)[:,:10],seq.lut[y])
            grad = torch.autograd.grad(loss,modes)
            values = []
            for k,t in zip(self.v,grad):
                g = flat(t)
                blocks=[g,g@self.v[k],g@self.rand[k]]
                if self.side:
                    free=g-blocks[1]@self.v[k].T
                    blocks.extend(l.T@free for l in self.side[k])
                values.append(torch.stack([m.square().sum() for m in blocks]))
            energy.add_(torch.stack(values))
        assert torch.isfinite(energy).all()
        return dict(zip(self.v,energy.tolist()))

    @torch.no_grad()
    def inspect(self,net,seq,stage):
        replica = deepcopy(net).eval()
        layers = embed(replica,seq,self.kind)
        sims = [similarity(a,b) for a,b in zip(self.features,layers)]
        assert len(layers)==len(sims)==(6 if self.kind=="cnn" else 14)
        with torch.enable_grad():
            grads = self.gradient(replica,seq)
        dest, current = roster(replica),roster(net)
        parts = defaultdict(list)
        rows = {}
        whole = {}
        right = {}
        random = {}
        directional = {}
        control = {}
        missing = {}
        for k,p in dest.items():
            assert p.data_ptr()!=current[k].data_ptr()
            mat = k in self.v
            t = region(k,self.kind)
            for label in ["all","matrix" if mat else "aux","r"+str(t)]:
                parts[label].append(k)
            if not mat:
                parts["token" if p.ndim==3 else "vector"].append(k)
            w = self.origin[k]
            dw = p-w
            vals = [w.square().sum(),dw.square().sum()]
            if mat:
                delta = flat(dw)
                v,r = self.v[k],self.rand[k]
                a,b = delta@v,delta@r
                right[k] = a@v.T
                random[k] = (b@r.T)*(a.norm()/b.norm().clamp_min(1e-25))
                vals.extend([a.square().sum(),b.square().sum()])
                if self.side:
                    free=delta-right[k]
                    l,h=self.side[k]
                    first=l@(l.T@free)
                    second=h@(h.T@free)
                    directional[k]=first
                    control[k]=second*(first.norm()/second.norm().clamp_min(1e-25))
                    missing[k]=[first.square().sum().item()]+grads[k][3:]
            whole[k] = torch.stack(vals)
        for k,z in whole.items():
            rows[k] = z.tolist()+grads.get(k,[])[:3]
        edits = {"raw":two_scores(replica,seq,stage)}
        projected={"project":right,"random":random}
        if self.side:
            projected.update(left=directional,left_random=control)
        for name,keys in list(parts.items())+[(key,list(value)) for key,value in projected.items()]:
            for k in keys:
                if name in projected:
                    flat(dest[k]).sub_(projected[name][k])
                else:
                    dest[k].copy_(self.origin[k])
            edits[name] = two_scores(replica,seq,stage)
            for k in keys:
                dest[k].copy_(current[k])
        assert all(torch.equal(p,current[k]) for k,p in dest.items())
        report=dict(feature=sims,layer=rows,restore=edits)
        if self.side:
            report["missing"]=missing
        return report
