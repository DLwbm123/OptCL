"""A finite update from any base optimizer, independent of model and output shape."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
import torch
from .solver import solve


def norm(x):
    return float(torch.linalg.vector_norm(x,dtype=torch.float64))


def dots(rows, x):
    if not rows:
        return np.zeros(0,dtype=np.float64)
    # No P x P arrays and no history matrix of decoded floating point gradients.
    return torch.stack([torch.sum(h.vector()*x,dtype=torch.float64) for h in rows]).cpu().numpy()


@dataclass
class Response:
    codes: torch.Tensor
    scales: torch.Tensor
    dim: int
    error: float
    signed: float = 0.
    path: float = 0.

    @classmethod
    def encode(cls, x, width=256):
        if x.ndim!=1 or x.dtype!=torch.float32 or not x.isfinite().all():
            raise ValueError("expected a finite FP32 vector")
        size = x.numel()
        a = torch.nn.functional.pad(x,(0,(-size)%width)).view(-1,width)
        scale = a.abs().amax(1,keepdim=True)/127.
        y = (a/scale.clamp_min(torch.finfo(x.dtype).tiny)).round().clamp_(-127,127).to(torch.int8)
        record = cls(y,scale,size,0.)
        record.error = norm(x-record.vector())
        return record

    def vector(self):
        return (self.codes.float()*self.scales).flatten()[:self.dim]


class Window:
    """Wrap a sequence of ordinary optimizer steps. All trainable tensors must stay aligned.

    The closure returns one deterministic scalar using the current training panel.
    Give only writable FP32 tensors, e.g. low-rank factors with a frozen base.
    The controller never modifies the base optimizer's gradients or moments.
    """

    def __init__(self,parameters,capacity=10,mode="robust"):
        self.params = tuple(p for p in parameters if p.requires_grad)
        if (not self.params or len({id(p) for p in self.params})!=len(self.params) or
                len({p.device for p in self.params})!=1 or any(p.dtype!=torch.float32 for p in self.params)):
            raise ValueError("need a fixed list of distinct single-device FP32 parameters")
        if mode not in ("robust","nominal","recent","unprotected","radial") or capacity<1:
            raise ValueError("unknown control or invalid capacity")
        self.capacity,self.mode = capacity,mode
        self.shapes = tuple(p.shape for p in self.params)
        self.rows = []
        self.gram = np.zeros((0,0),dtype=np.float64)
        self.origin = None
        self.versions = self._versions()

    def _versions(self):
        return tuple(p._version for p in self.params)

    def _ready(self):
        if self.origin is not None:
            raise RuntimeError("window already open")
        if self._versions()!=self.versions or tuple(p.shape for p in self.params)!=self.shapes:
            raise RuntimeError("parameters changed outside a window")

    def _point(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params])

    @torch.no_grad()
    def _write(self,point):
        start = 0
        for p in self.params:
            p.copy_(point.narrow(0,start,p.numel()).view_as(p))
            start += p.numel()

    def _observe(self,closure):
        with torch.enable_grad():
            value = closure()
            if value.ndim!=0 or not torch.isfinite(value):
                raise ValueError("closure must return a finite scalar")
            gradients = torch.autograd.grad(value,self.params,allow_unused=True)
        g = torch.cat([(torch.zeros_like(p) if v is None else v.detach()).reshape(-1)
                       for p,v in zip(self.params,gradients)])
        scale = norm(g)
        if not isfinite(scale):
            raise FloatingPointError("invalid response")
        if scale>0:
            g.div_(scale)
        return float(value.detach()),g,scale

    @torch.no_grad()
    def remember(self,closure):
        """Save one signed, normalized task gradient at its accepted endpoint."""
        self._ready()
        value,g,size = self._observe(closure)
        if size==0:
            return dict(loss=value,stored=False,gradient=0.)
        item = Response.encode(g)
        if len(self.rows)==self.capacity:
            self.rows.pop(0)
            self.gram = self.gram[1:,1:]
        self.rows.append(item)
        a = dots(self.rows,item.vector())
        self.gram = np.pad(self.gram,((0,1),(0,1)))
        self.gram[-1,:] = self.gram[:,-1] = a
        return dict(loss=value,stored=True,gradient=size,relative_error=item.error)

    def begin(self):
        self._ready()
        self.origin = self._point()

    def state_dict(self):
        """Return numerical controller state only, alongside the matching model and optimizer."""
        self._ready()
        return dict(version=1,capacity=self.capacity,mode=self.mode,
                    shapes=[list(s) for s in self.shapes],
                    rows=[dict(codes=h.codes.detach().cpu().clone(),scales=h.scales.detach().cpu().clone(),
                               error=h.error,signed=h.signed,path=h.path) for h in self.rows])

    @torch.no_grad()
    def load_state_dict(self,state):
        """Call on a new controller after restoring the corresponding weights."""
        self._ready()
        if (self.rows or state["version"]!=1 or self.mode!=state["mode"] or
                self.capacity!=state["capacity"] or len(state["rows"])>self.capacity or
                state["shapes"]!=[list(s) for s in self.shapes]):
            raise ValueError("incompatible response state")
        device=self.params[0].device
        n=sum(p.numel() for p in self.params)
        rows=[]
        for obj in state["rows"]:
            a,b=obj["codes"],obj["scales"]
            if (a.shape!=((n+255)//256,256) or b.shape!=(len(a),1) or
                    a.dtype!=torch.int8 or b.dtype!=torch.float32 or
                    not all(isfinite(obj[k]) for k in ("error","signed","path")) or
                    obj["path"]<0 or obj["error"]<0 or not torch.isfinite(b).all() or (b<0).any()):
                raise ValueError("invalid coded gradient")
            rows.append(Response(a.to(device,copy=True),b.to(device,copy=True),n,
                                 obj["error"],obj["signed"],obj["path"]))
        gram=np.zeros((len(rows),len(rows)),dtype=np.float64)
        for i,h in enumerate(rows):
            gram[:i+1,i]=gram[i,:i+1]=dots(rows[:i+1],h.vector())
        self.rows,self.gram=rows,gram

    @property
    def memory_bytes(self):
        """Coded directions, scales, Gram, error, signed displacement and path length."""
        return self.gram.nbytes+sum(h.codes.nbytes+h.scales.nbytes+24 for h in self.rows)

    @torch.no_grad()
    def commit(self,closure):
        """Project a proposed window. A failed closure leaves the proposal available for a retry."""
        if self.origin is None:
            raise RuntimeError("call begin() before ordinary optimizer steps")
        if tuple(p.shape for p in self.params)!=self.shapes:
            raise RuntimeError("parameter shapes changed")
        candidate = self._point()
        d = candidate-self.origin
        length = norm(d)
        if not isfinite(length):
            raise FloatingPointError("nonfinite proposal")
        result = dict(history=len(self.rows),length=length,fraction=0.,relative_norm=0.,
                      current_linear=0.,loss_change=0.,gap=0.,before=0.,after=0.,
                      attempts=0,correction=0.,certificate=0.,bound_violation=0.)
        if self.rows and length>0:
            try:
                self._act(candidate,d,length,closure,result)
                # Update using the actually stored FP32 endpoint, not the planned direction.
                actual = self._point()-self.origin
                delta = dots(self.rows,actual)
                travel = norm(actual)
            except BaseException:
                self._write(candidate)
                raise
            for h,jump in zip(self.rows,delta):
                h.signed += float(jump)
                h.path += travel
        self.origin = None
        self.versions = self._versions()
        return result

    def _act(self,candidate,d,length,closure,result):
        val,g,scale = self._observe(closure)
        b = dots(self.rows,d)
        errors = np.array([h.error for h in self.rows])
        if self.mode=="nominal":
            errors.fill(0)
        past = np.array([h.signed for h in self.rows])
        distance = np.array([h.path for h in self.rows])
        if self.mode!="recent":
            b += past+errors*distance
        b += errors*length
        proj = dots(self.rows,g) if self.mode!="unprotected" else np.zeros(len(b))
        answer = solve(self.gram-np.outer(proj,proj),b,errors,length)
        peak = float(b.max(initial=0.))
        result.update(before=peak,after=peak,gap=answer.gap,certificate=answer.bound,
                      correction=answer.radius/length)
        if answer.radius<=1.e-10*length:
            return
        u = g.mul(float(proj@answer.weights))
        for h,w in zip(self.rows,answer.weights):
            if w:
                u.add_(h.vector(),alpha=-float(w))
        for step in (1.,.5):
            result["attempts"] += 1
            self._write(candidate+step*u)
            applied = self._point()-candidate
            size = norm(applied)
            scores = b+dots(self.rows,applied)+errors*size
            upper = float(scores.max(initial=0.))
            reduction = peak-upper
            protected = self.mode!="unprotected"
            if not isfinite(upper) or size>.5001*length or (protected and reduction<=0):
                continue
            after = float(closure())
            if not isfinite(after) or (protected and after-val>scale*reduction):
                continue
            if self.mode=="radial":
                # Match the finite accepted length on this control's own trajectory.
                # This negative control has no projected or finite-guard guarantee.
                relative = norm(d+applied)/length
                self._write(self.origin+d*relative)
                applied = self._point()-candidate
                size = norm(applied)
                upper = float((b+dots(self.rows,applied)+errors*size).max(initial=0.))
                after = float(closure())
                if not isfinite(after):
                    raise FloatingPointError("invalid matched-length loss")
                result["matched_error"] = abs(norm(d+applied)/length-relative)
            projection = float(torch.sum(g*applied,dtype=torch.float64))
            violation = max(0.,upper-((1-step)*peak+step*answer.bound))
            result.update(fraction=step,relative_norm=size/length,current_linear=projection/length,
                          loss_change=after-val,after=upper,bound_violation=violation/length)
            return
        self._write(candidate)
