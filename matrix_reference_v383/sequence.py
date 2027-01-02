"""SPIN with an AdamW fast sequence (paper equations 7–9 and Algorithm 1)."""
import torch


class Spin(torch.optim.AdamW):
    """Only the stable weights are exposed for evaluation. Buffers follow the trainer."""

    def __init__(self,model,lr,alpha=.05,beta=.05):
        super().__init__(model.parameters(),lr=lr,betas=(.9,.999),eps=1.e-8,weight_decay=0.)
        self.ps=self.param_groups[0]["params"]
        self.fast=[x.detach().clone() for x in self.ps]
        self.slow=[x.detach().clone() for x in self.ps]
        self.alpha=alpha
        self.beta=beta
        self.active=False
        self.steps=0
        self.fit=0
        self.evaluated=0
        self.handle=model.register_forward_pre_hook(self.prepare)

    @torch.no_grad()
    def prepare(self,model,args):
        if model.training:
            assert not self.active
            # x = phi + beta * (theta - phi)
            torch._foreach_copy_(self.ps,self.fast)
            torch._foreach_lerp_(self.ps,self.slow,self.beta)
            self.active=True
            self.fit+=1
        else:
            # No evaluation at the fast or interpolation point.
            assert not self.active
            self.evaluated+=1

    @torch.no_grad()
    def step(self,closure=None):
        assert self.active and closure is None and all(x.grad is not None for x in self.ps)
        # Preserve the gradients computed at x. AdamW must start at phi.
        torch._foreach_copy_(self.ps,self.fast)
        super().step()
        torch._foreach_copy_(self.fast,self.ps)
        torch._foreach_lerp_(self.slow,self.fast,self.alpha)
        torch._foreach_copy_(self.ps,self.slow)
        self.active=False
        self.steps+=1


def verify_sequence():
    """A deterministic two-coordinate CUDA check against the scalar Adam equations."""
    import math

    class Map(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w=torch.nn.Parameter(torch.tensor([.3,-.1],device="cuda",dtype=torch.float32))
        def forward(self):
            return self.w

    net=Map()
    opt=Spin(net,lr=.02)
    phi=[.3,-.1]
    theta=phi[:]
    first=[0.,0.]
    second=[0.,0.]
    for i,b in enumerate(((.5,.6),(-.3,.7),(.42,-.01),(.9,-.1),(-.1,-.9)),start=1):
        net.train()
        opt.zero_grad()
        x=net()
        target=torch.tensor(b,device=x.device)
        at=[.95*p+.05*t for p,t in zip(phi,theta)]
        assert max(abs(q-v) for q,v in zip(x.tolist(),at))<2.e-6
        ((x-target).square().sum()*.5).backward()
        opt.step()
        for k in (0,1):
            g=at[k]-b[k]
            first[k]=.9*first[k]+.1*g
            second[k]=.999*second[k]+.001*g*g
            phi[k]-=.02*(first[k]/(1.-.9**i))/(math.sqrt(second[k]/(1.-.999**i))+1.e-8)
            theta[k]+=.05*(phi[k]-theta[k])
        net.eval()
        stable=net().tolist()
        assert max(abs(q-v) for q,v in zip(stable,theta))<2.e-6
        assert max(abs(q-v) for q,v in zip(opt.fast[0].tolist(),phi))<2.e-6
    opt.handle.remove()
